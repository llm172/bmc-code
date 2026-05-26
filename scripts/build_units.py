from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bmc_grpo import BMCConfig, build_curriculum_units
from bmc_grpo.units import fallback_text_update_features


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build BMC curriculum units.")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--features-npz", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--fallback-text-features", action="store_true")
    args = parser.parse_args()

    config = BMCConfig.from_yaml(args.config) if args.config else BMCConfig()
    rows = read_jsonl(args.train_jsonl)
    ids = [str(row.get("id", i)) for i, row in enumerate(rows)]

    if args.features_npz:
        features = np.load(args.features_npz, allow_pickle=True)
        feature_ids = [str(x) for x in features["ids"].tolist()]
        order = [feature_ids.index(item_id) for item_id in ids]
        update_features = features["update_features"][order]
        success_counts = features["success_counts"][order]
        num_init_responses = int(features["num_init_responses"])
    elif args.fallback_text_features:
        prompts = [str(row["prompt"]) for row in rows]
        update_features = fallback_text_update_features(prompts, config.projection_dim, config.seed)
        success_counts = np.zeros(len(rows), dtype=np.int64)
        num_init_responses = config.init_responses
    else:
        raise SystemExit("Provide --features-npz for paper-style units or --fallback-text-features for plumbing tests.")

    units = build_curriculum_units(
        ids=ids,
        update_features=update_features,
        success_counts=success_counts,
        num_init_responses=num_init_responses,
        config=config,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    units.to_json(args.output)
    print(f"wrote {units.num_units} units to {args.output}")


if __name__ == "__main__":
    main()
