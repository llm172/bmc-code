# Bandit-Driven Meta-Curriculum for GRPO

This repository contains an anonymous reference implementation of Bandit-Driven
Meta-Curriculum (BMC) for data-efficient RL post-training with GRPO-style
optimizers.

BMC is designed as a thin curriculum layer around public GRPO implementations,
such as Hugging Face TRL's `GRPOTrainer`. It does not change the GRPO objective.
Instead, it:

1. builds fixed curriculum units from initialization-time update and learnability
   features;
2. selects one unit per meta-round with a discounted Thompson-style teacher;
3. runs a short block of GRPO updates on that unit;
4. updates the teacher from short-horizon improvement on a disjoint
   meta-validation split.

## Repository Layout

```text
bmc_grpo/
  config.py              # Serializable BMC configuration
  teacher.py             # Discounted Thompson teacher and feedback mapping
  units.py               # Curriculum-unit construction
  gradient_sketch.py     # Random-projected gradient feature helpers
  rewards.py             # Format/correctness reward utilities
scripts/
  build_units.py         # Offline curriculum-unit construction
  train_bmc_trl.py       # TRL GRPOTrainer integration skeleton
  smoke_test.py          # Fast unit-level sanity check
configs/
  bmc_qwen_math.yaml     # Example anonymous experiment config
```

## Installation

```bash
pip install -e .
pip install "trl>=0.17" transformers datasets accelerate scikit-learn pyyaml
```

The latest TRL documentation exposes `GRPOTrainer` with `model`,
`reward_funcs`, `args`, `train_dataset`, and `eval_dataset` arguments; this
implementation keeps the BMC layer outside that public API.

## Data Format

The scripts expect JSONL files with at least:

```json
{"id": "item-0001", "prompt": "Solve ...", "answer": "42"}
```

Recommended split discipline:

| Split | RL updates | Teacher feedback | Model selection | Final reporting |
| --- | --- | --- | --- | --- |
| `train` | yes | no | no | no |
| `meta` | no | yes | no | no |
| `val` | no | no | yes | no |
| `test` | no | no | no | yes |

## Offline Unit Construction

If initialization-time projected update features and pass counts have already
been computed, place them in a `.npz` file:

```text
ids: object/string array, shape [n]
update_features: float array, shape [n, d]
success_counts: int array, shape [n]
num_init_responses: int scalar
```

Then run:

```bash
python scripts/build_units.py \
  --train-jsonl data/train.jsonl \
  --features-npz artifacts/init_features.npz \
  --output artifacts/units.json
```

For quick plumbing tests, `scripts/build_units.py` can derive deterministic text
features from prompts with `--fallback-text-features`. Use that mode only to
verify the pipeline; paper-style experiments should use initialization-time
update features.

## BMC + TRL Training

```bash
accelerate launch scripts/train_bmc_trl.py \
  --config configs/bmc_qwen_math.yaml \
  --units artifacts/units.json \
  --train-jsonl data/train.jsonl \
  --meta-jsonl data/meta.jsonl
```

`train_bmc_trl.py` is intentionally a light adapter. For each meta-round it
selects a curriculum unit, builds the corresponding training subset, runs a
bounded GRPO block with TRL, evaluates the meta split with greedy decoding, and
feeds the improvement back to the BMC teacher.

The default configuration uses `B=100`, `K=10` for a 1,000-example training
pool, `M=8`, `d=128`, `T=500`, `N_step=25`, `R=20`, and `W=8`.

## Anonymous Release Checklist

- Keep repository names, configs, paths, and experiment logs free of author,
  institution, machine, and private cluster identifiers.
- Do not commit model checkpoints, generated completions containing private
  paths, API keys, or private dataset mirrors.
- Keep `Dmeta`, `Dval`, and test data separated in code and documentation.
- Report all budget, block length, memory window, projection dimension, and
  response-sampling settings in the paper appendix.

## Smoke Test

```bash
python scripts/smoke_test.py
```

The smoke test exercises unit construction, teacher selection, feedback
normalization, and teacher updates without downloading a model.
