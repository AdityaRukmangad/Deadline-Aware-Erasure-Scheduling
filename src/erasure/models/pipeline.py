"""Retrain pipeline with the fixed overheads a production retrain pays (decision (b), Dec 2026).

One erasure retrain of a set of shards =
  per shard : load the shard's training rows from an on-disk store (np.load, memory-mapped) + fit
  fixed    : validate the updated ensemble on a held-out set of `validate_n` records + deploy it
             (serialise every shard model to disk with joblib)
Each step is timed separately (CPU s and wall s), so calibration can attribute the fixed part (c_a) and the
per-shard part (c_s) from measurement instead of assumption. With all options off, this reduces to the
fit-only cost of ShardedEnsemble.
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from erasure.models.sisa import ShardedEnsemble


@dataclass(frozen=True)
class PipelineConfig:
    load_from_disk: bool = True
    validate_n: int = 2000  # 0 = no validation step
    deploy: bool = True


@dataclass
class StepTimes:
    load: float = 0.0
    fit: float = 0.0
    validate: float = 0.0
    deploy: float = 0.0
    cpu_total: float = 0.0
    wall_total: float = 0.0
    sample_passes: float = 0.0
    n_shards: int = 0


@dataclass
class RetrainPipeline:
    ensemble: ShardedEnsemble
    X: np.ndarray
    y: np.ndarray
    cfg: PipelineConfig = PipelineConfig()
    workdir: Path | None = None
    _store: Path | None = field(default=None, init=False)
    _tmp: tempfile.TemporaryDirectory | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.workdir is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="erasure-pipeline-")
            self.workdir = Path(self._tmp.name)
        self.workdir.mkdir(parents=True, exist_ok=True)
        if self.cfg.load_from_disk:
            self._store = self.workdir / "store"
            self._store.mkdir(exist_ok=True)
            np.save(self._store / "X.npy", self.X)
            np.save(self._store / "y.npy", self.y)

    def _rows(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.cfg.load_from_disk:
            return self.X, self.y
        Xm = np.load(self._store / "X.npy", mmap_mode="r")
        ym = np.load(self._store / "y.npy", mmap_mode="r")
        return np.asarray(Xm[ids]), np.asarray(ym[ids])  # materialise only the shard's rows

    def retrain(self, shard_members: dict[int, np.ndarray], validation_ids: np.ndarray) -> StepTimes:
        """Rebuild the given shards on the given members, then validate and deploy. Returns timings."""
        st = StepTimes(n_shards=len(shard_members))
        c_start, w_start = time.process_time(), time.perf_counter()
        for s, ids in shard_members.items():
            ids = np.sort(np.asarray(ids, dtype=np.int64))
            t0 = time.perf_counter()
            if self.cfg.load_from_disk and len(ids):
                sub_X, sub_y = self._rows(ids)
                local = np.arange(len(ids))
                t1 = time.perf_counter()
                n_before = len(self.ensemble.fits)
                self.ensemble.fit_shard(s, local, sub_X, sub_y)
                self.ensemble.members[s] = ids  # record global ids, not local positions
            else:
                t1 = time.perf_counter()
                n_before = len(self.ensemble.fits)
                self.ensemble.fit_shard(s, ids, self.X, self.y)
            st.load += t1 - t0
            st.fit += time.perf_counter() - t1
            st.sample_passes += sum(f.sample_passes for f in self.ensemble.fits[n_before:])
        if self.cfg.validate_n > 0 and len(validation_ids):
            t0 = time.perf_counter()
            v = validation_ids[-self.cfg.validate_n:]
            self.ensemble.predict_proba(self.X[v])
            st.validate = time.perf_counter() - t0
        if self.cfg.deploy:
            t0 = time.perf_counter()
            joblib.dump({s: m for s, m in self.ensemble.models.items()}, self.workdir / "deployed.joblib", compress=0)
            st.deploy = time.perf_counter() - t0
        st.cpu_total = time.process_time() - c_start
        st.wall_total = time.perf_counter() - w_start
        return st

    def close(self) -> None:
        if self._tmp is not None:
            self._tmp.cleanup()
