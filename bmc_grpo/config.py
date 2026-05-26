from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BMCConfig:
    """Configuration for Bandit-Driven Meta-Curriculum."""

    unit_size: int = 100
    num_units: int | None = None
    init_responses: int = 8
    projection_dim: int = 128
    total_updates: int = 500
    block_updates: int = 25
    memory_window: float = 8.0
    feedback_epsilon: float = 1e-8
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BMCConfig":
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("PyYAML is required to read YAML config files.") from exc
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        bmc_data = data.get("bmc", data)
        valid = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in bmc_data.items() if k in valid})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def discount(self) -> float:
        import math

        if self.memory_window <= 0:
            raise ValueError("memory_window must be positive")
        return math.exp(-1.0 / self.memory_window)

    @property
    def meta_rounds(self) -> int:
        if self.total_updates <= 0:
            raise ValueError("total_updates must be positive")
        if self.block_updates <= 0:
            raise ValueError("block_updates must be positive")
        return (self.total_updates + self.block_updates - 1) // self.block_updates

    def resolved_num_units(self, num_train_items: int) -> int:
        if num_train_items <= 0:
            raise ValueError("num_train_items must be positive")
        if self.num_units is not None:
            return max(2, min(int(self.num_units), num_train_items))
        return min(num_train_items, max(2, num_train_items // max(1, self.unit_size)))
