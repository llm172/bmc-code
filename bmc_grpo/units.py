from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import json
import numpy as np

from .config import BMCConfig


@dataclass(frozen=True)
class CurriculumUnits:
    ids: list[str]
    labels: list[int]
    members: dict[int, list[str]]
    config: dict

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "CurriculumUnits":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        members = {int(k): list(v) for k, v in data["members"].items()}
        return cls(
            ids=list(data["ids"]),
            labels=[int(x) for x in data["labels"]],
            members=members,
            config=dict(data.get("config", {})),
        )

    @property
    def num_units(self) -> int:
        return len(self.members)

    def ids_for_unit(self, unit_id: int) -> list[str]:
        return list(self.members[int(unit_id)])


def smoothed_learnability(
    success_counts: np.ndarray,
    num_init_responses: int,
    a0: float = 1.0,
    b0: float = 1.0,
) -> np.ndarray:
    success_counts = np.asarray(success_counts, dtype=np.float64)
    p_hat = (success_counts + a0) / (float(num_init_responses) + a0 + b0)
    return p_hat * (1.0 - p_hat)


def normalize_update_features(update_features: np.ndarray) -> np.ndarray:
    update_features = np.asarray(update_features, dtype=np.float64)
    norms = np.linalg.norm(update_features, axis=1, keepdims=True)
    return update_features / np.maximum(norms, 1e-12)


def standardize_column(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1, 1)
    return (values - values.mean()) / max(float(values.std()), 1e-12)


def build_curriculum_units(
    ids: Iterable[str],
    update_features: np.ndarray,
    success_counts: np.ndarray,
    num_init_responses: int,
    config: BMCConfig,
) -> CurriculumUnits:
    ids = [str(x) for x in ids]
    if len(ids) < 2:
        raise ValueError("BMC requires at least two training items")
    update_features = np.asarray(update_features, dtype=np.float64)
    if update_features.shape[0] != len(ids):
        raise ValueError("update_features and ids must have the same length")
    if len(success_counts) != len(ids):
        raise ValueError("success_counts and ids must have the same length")

    v = normalize_update_features(update_features)
    u = standardize_column(smoothed_learnability(success_counts, num_init_responses))
    z = np.concatenate([v, u], axis=1)

    num_units = config.resolved_num_units(len(ids))
    raw_labels = _kmeans_labels(z, num_units, config.seed)
    labels, members = _reindex_nonempty_units(ids, raw_labels)

    return CurriculumUnits(
        ids=ids,
        labels=labels.tolist(),
        members=members,
        config=config.to_dict(),
    )


def fallback_text_update_features(
    prompts: list[str],
    projection_dim: int,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic text feature fallback for pipeline tests only."""

    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    tfidf = TfidfVectorizer(max_features=max(256, projection_dim * 4))
    x = tfidf.fit_transform(prompts)
    if x.shape[1] <= projection_dim:
        dense = x.toarray()
    else:
        svd = TruncatedSVD(n_components=projection_dim, random_state=seed)
        dense = svd.fit_transform(x)
    if dense.shape[1] < projection_dim:
        pad = np.zeros((dense.shape[0], projection_dim - dense.shape[1]))
        dense = np.concatenate([dense, pad], axis=1)
    return dense.astype(np.float64)


def _kmeans_labels(features: np.ndarray, num_units: int, seed: int) -> np.ndarray:
    try:
        from sklearn.cluster import KMeans

        kmeans = KMeans(n_clusters=num_units, n_init="auto", random_state=seed)
        return kmeans.fit_predict(features).astype(int)
    except ImportError:
        return _numpy_kmeans_labels(features, num_units, seed)


def _numpy_kmeans_labels(features: np.ndarray, num_units: int, seed: int, max_iter: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = features.shape[0]
    centers = features[rng.choice(n, size=num_units, replace=False)].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(max_iter):
        distances = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        next_labels = distances.argmin(axis=1)
        if np.array_equal(next_labels, labels):
            break
        labels = next_labels
        for k in range(num_units):
            mask = labels == k
            if np.any(mask):
                centers[k] = features[mask].mean(axis=0)
            else:
                centers[k] = features[rng.integers(0, n)]
    return labels


def _reindex_nonempty_units(ids: list[str], labels: np.ndarray) -> tuple[np.ndarray, dict[int, list[str]]]:
    unique_labels = sorted(int(label) for label in np.unique(labels))
    label_map = {old: new for new, old in enumerate(unique_labels)}
    reindexed = np.asarray([label_map[int(label)] for label in labels], dtype=int)
    members: dict[int, list[str]] = {k: [] for k in range(len(unique_labels))}
    for item_id, label in zip(ids, reindexed, strict=True):
        members[int(label)].append(item_id)
    return reindexed, members
