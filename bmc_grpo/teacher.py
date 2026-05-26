from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def feedback_from_accuracy(
    previous_accuracy: float,
    current_accuracy: float,
    meta_size: int,
    epsilon: float = 1e-8,
) -> float:
    """Map short-horizon held-out improvement to a bounded teacher signal."""

    if meta_size <= 0:
        raise ValueError("meta_size must be positive")
    previous_accuracy = float(np.clip(previous_accuracy, 0.0, 1.0))
    current_accuracy = float(np.clip(current_accuracy, 0.0, 1.0))
    delta = current_accuracy - previous_accuracy
    tau = np.sqrt(previous_accuracy * (1.0 - previous_accuracy) / meta_size + epsilon)
    return float(np.clip(delta / tau, 0.0, 1.0))


@dataclass
class TeacherState:
    alpha: list[float]
    beta: list[float]
    rounds: int


class DiscountedThompsonTeacher:
    """Discounted Thompson-style teacher over fixed curriculum units."""

    def __init__(
        self,
        num_units: int,
        memory_window: float,
        seed: int = 42,
        initial_alpha: float = 1.0,
        initial_beta: float = 1.0,
    ) -> None:
        if num_units < 2:
            raise ValueError("num_units must be at least 2")
        if memory_window <= 0:
            raise ValueError("memory_window must be positive")
        self.num_units = int(num_units)
        self.gamma = float(np.exp(-1.0 / memory_window))
        self.alpha = np.full(self.num_units, float(initial_alpha), dtype=np.float64)
        self.beta = np.full(self.num_units, float(initial_beta), dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self.rounds = 0

    def select(self) -> int:
        samples = self.rng.beta(self.alpha, self.beta)
        return int(np.argmax(samples))

    def update(self, unit_id: int, feedback: float) -> None:
        if not 0 <= unit_id < self.num_units:
            raise IndexError(f"unit_id {unit_id} out of range")
        g = float(np.clip(feedback, 0.0, 1.0))
        self.alpha *= self.gamma
        self.beta *= self.gamma
        self.alpha[unit_id] += g
        self.beta[unit_id] += 1.0 - g
        self.rounds += 1

    def mean(self) -> np.ndarray:
        return self.alpha / (self.alpha + self.beta)

    def state_dict(self) -> TeacherState:
        return TeacherState(
            alpha=self.alpha.tolist(),
            beta=self.beta.tolist(),
            rounds=self.rounds,
        )

    def load_state_dict(self, state: TeacherState | dict) -> None:
        if isinstance(state, dict):
            state = TeacherState(**state)
        alpha = np.asarray(state.alpha, dtype=np.float64)
        beta = np.asarray(state.beta, dtype=np.float64)
        if alpha.shape != (self.num_units,) or beta.shape != (self.num_units,):
            raise ValueError("teacher state has incompatible shape")
        self.alpha = alpha
        self.beta = beta
        self.rounds = int(state.rounds)
