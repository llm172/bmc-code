from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from bmc_grpo import BMCConfig, CurriculumUnits, DiscountedThompsonTeacher, feedback_from_accuracy
from bmc_grpo.rewards import exact_answer_success, make_rule_reward


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rows_by_ids(rows: list[dict], ids: list[str]) -> list[dict]:
    lookup = {str(row.get("id", i)): row for i, row in enumerate(rows)}
    return [lookup[item_id] for item_id in ids if item_id in lookup]


def greedy_accuracy(model: Any, tokenizer: Any, rows: list[dict], max_new_tokens: int) -> float:
    correct = 0
    model.eval()
    for row in rows:
        inputs = tokenizer(str(row["prompt"]), return_tensors="pt").to(model.device)
        output_ids = model.generate(
            **inputs,
            do_sample=False,
            temperature=None,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
        completion = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
        correct += int(exact_answer_success(completion, str(row["answer"])))
    return correct / max(1, len(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BMC around TRL GRPOTrainer.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--units", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--meta-jsonl", type=Path, required=True)
    args = parser.parse_args()

    raw_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    bmc_config = BMCConfig.from_yaml(args.config)
    model_name = raw_config["model"]["name_or_path"]
    output_dir = Path(raw_config["training"]["output_dir"])
    max_new_tokens = int(raw_config.get("eval", {}).get("max_new_tokens", 512))

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=raw_config["model"].get("torch_dtype", "auto"),
        device_map=raw_config["model"].get("device_map", "auto"),
    )

    train_rows = read_jsonl(args.train_jsonl)
    meta_rows = read_jsonl(args.meta_jsonl)
    units = CurriculumUnits.from_json(args.units)
    teacher = DiscountedThompsonTeacher(
        num_units=units.num_units,
        memory_window=bmc_config.memory_window,
        seed=bmc_config.seed,
    )

    base_grpo_args = dict(raw_config["training"].get("grpo_args", {}))
    reward_func = make_rule_reward()
    previous_acc = greedy_accuracy(model, tokenizer, meta_rows, max_new_tokens)
    updates_done = 0
    round_id = 0

    while updates_done < bmc_config.total_updates:
        unit_id = teacher.select()
        block_steps = min(bmc_config.block_updates, bmc_config.total_updates - updates_done)
        subset_rows = rows_by_ids(train_rows, units.ids_for_unit(unit_id))
        if not subset_rows:
            teacher.update(unit_id, 0.0)
            continue

        round_dir = output_dir / f"round_{round_id:04d}_unit_{unit_id:03d}"
        grpo_args = copy.deepcopy(base_grpo_args)
        grpo_args.update(
            output_dir=str(round_dir),
            max_steps=block_steps,
            seed=bmc_config.seed + round_id,
            data_seed=bmc_config.seed + round_id,
        )
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=reward_func,
            args=GRPOConfig(**grpo_args),
            train_dataset=Dataset.from_list(subset_rows),
            processing_class=tokenizer,
        )
        trainer.train()

        current_acc = greedy_accuracy(model, tokenizer, meta_rows, max_new_tokens)
        feedback = feedback_from_accuracy(
            previous_accuracy=previous_acc,
            current_accuracy=current_acc,
            meta_size=len(meta_rows),
            epsilon=bmc_config.feedback_epsilon,
        )
        teacher.update(unit_id, feedback)
        previous_acc = current_acc
        updates_done += block_steps
        round_id += 1

        state_path = output_dir / "teacher_state.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(teacher.state_dict().__dict__, indent=2), encoding="utf-8")

    model.save_pretrained(output_dir / "final_model")
    tokenizer.save_pretrained(output_dir / "final_model")


if __name__ == "__main__":
    main()
