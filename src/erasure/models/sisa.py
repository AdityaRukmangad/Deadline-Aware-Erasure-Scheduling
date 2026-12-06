"""SISA-style sharded ensemble with exact unlearning by shard retraining (Bourtoule et al. 2021).

Scope guard: no new unlearning algorithm. Each shard is an independent learner trained from scratch on
its records; erasing a record = retraining its shard from scratch without it. No slicing (slices would only
change the cost of a retrain, not exactness).

Determinism (M9): a shard's learner always uses the same random_state (derived from the ensemble seed and
the shard index) and its rows are sorted by record id, so retraining a shard after deletions gives exactly
the model that a fresh fit on the remaining records gives.

Cost meter: every fit records sample-passes (rows x learner passes; see `passes_of`) and CPU seconds.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.base import clone

LearnerFactory = Callable[[int], object]  # random_state -> unfitted sklearn estimator


def make_learner(name: str) -> LearnerFactory:
    """The three learners of spec section 7 (sklearn only; LightGBM not added)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if name == "lr":
        return lambda rs: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=rs))
    if name == "hgb":
        return lambda rs: HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=rs)
    if name == "rf":
        return lambda rs: RandomForestClassifier(n_estimators=50, min_samples_leaf=5, n_jobs=1, random_state=rs)
    raise ValueError(f"unknown learner {name!r}")


def passes_of(model) -> float:
    """Learner passes over the data for one fit (sample-passes = rows x passes).
    LR: optimiser iterations; HGB: boosting iterations; RF: number of trees (each sees a bootstrap of n rows)."""
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if hasattr(est, "n_iter_"):
        return float(np.max(est.n_iter_))
    if hasattr(est, "n_estimators"):
        return float(est.n_estimators)
    return 1.0


def shard_of(record_ids: np.ndarray, S: int, seed: int) -> np.ndarray:
    """Deterministic, seed-dependent uniform shard assignment (stable hash of (seed, record id))."""
    salt = seed.to_bytes(8, "little", signed=False)
    return np.array([int.from_bytes(hashlib.blake2b(salt + int(r).to_bytes(8, "little"), digest_size=8).digest(),
                                    "little") % S for r in record_ids], dtype=np.int64)


@dataclass
class FitRecord:
    shard: int
    n_rows: int
    sample_passes: float
    cpu_seconds: float
    wall_seconds: float


@dataclass
class ShardedEnsemble:
    S: int
    learner: LearnerFactory
    seed: int
    models: dict[int, object] = field(default_factory=dict)
    members: dict[int, np.ndarray] = field(default_factory=dict)  # shard -> sorted record ids it was trained on
    fits: list[FitRecord] = field(default_factory=list)

    def shard_seed(self, s: int) -> int:
        return int(np.random.SeedSequence([self.seed, s]).generate_state(1)[0] % (2**31 - 1))

    def fit_shard(self, s: int, record_ids: np.ndarray, X: np.ndarray, y: np.ndarray) -> None:
        """Train shard s from scratch on the given records (rows looked up by record id = row index)."""
        ids = np.sort(np.asarray(record_ids, dtype=np.int64))
        self.members[s] = ids
        if len(ids) == 0 or len(np.unique(y[ids])) < 2:
            self.models[s] = None  # cannot fit a classifier; shard abstains
            self.fits.append(FitRecord(s, len(ids), 0.0, 0.0, 0.0))
            return
        model = self.learner(self.shard_seed(s))
        c0, w0 = time.process_time(), time.perf_counter()
        model.fit(X[ids], y[ids])
        cpu, wall = time.process_time() - c0, time.perf_counter() - w0
        self.models[s] = model
        self.fits.append(FitRecord(s, len(ids), len(ids) * passes_of(model), cpu, wall))

    def fit_all(self, record_ids: np.ndarray, X: np.ndarray, y: np.ndarray) -> None:
        ids = np.asarray(record_ids, dtype=np.int64)
        sh = shard_of(ids, self.S, self.seed)
        for s in range(self.S):
            self.fit_shard(s, ids[sh == s], X, y)

    def erase(self, record_ids, X: np.ndarray, y: np.ndarray) -> list[int]:
        """Exact unlearning: retrain every shard holding any of the records, without them. Returns shards rebuilt."""
        drop = set(int(r) for r in record_ids)
        touched = [s for s, m in self.members.items() if drop.intersection(m.tolist())]
        for s in touched:
            keep = np.array([r for r in self.members[s] if int(r) not in drop], dtype=np.int64)
            self.fit_shard(s, keep, X, y)
        return touched

    def contains(self, record_id: int) -> bool:
        return any(record_id in set(m.tolist()) for m in self.members.values())

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Aggregation: mean of shard positive-class probabilities over shards that have a model."""
        probs = [m.predict_proba(X)[:, list(m.classes_).index(1)] for m in self.models.values() if m is not None]
        if not probs:
            return np.full(len(X), 0.5)
        return np.mean(probs, axis=0)
