from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bmc_grpo import BMCConfig, DiscountedThompsonTeacher, build_curriculum_units, feedback_from_accuracy


def main() -> None:
    config = BMCConfig(unit_size=5, projection_dim=8, seed=7)
    rng = np.random.default_rng(7)
    ids = [f"item-{i:03d}" for i in range(24)]
    update_features = rng.normal(size=(len(ids), config.projection_dim))
    success_counts = rng.integers(0, config.init_responses + 1, size=len(ids))

    units = build_curriculum_units(
        ids=ids,
        update_features=update_features,
        success_counts=success_counts,
        num_init_responses=config.init_responses,
        config=config,
    )
    assert units.num_units == config.resolved_num_units(len(ids))
    assert sum(len(v) for v in units.members.values()) == len(ids)

    teacher = DiscountedThompsonTeacher(units.num_units, memory_window=4, seed=7)
    unit_id = teacher.select()
    feedback = feedback_from_accuracy(0.40, 0.45, meta_size=100)
    teacher.update(unit_id, feedback)
    assert teacher.rounds == 1
    assert 0.0 <= feedback <= 1.0
    print("smoke test passed")


if __name__ == "__main__":
    main()
