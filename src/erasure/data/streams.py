"""Turn a Dataset into an ordered, timestamped record stream (record id = row index in the Dataset).

Order rules (D14):
- acsincome: by survey year (real temporal drift); shuffled within a year.
- adult: injected covariate drift — rows grouped into age quartiles presented in increasing order
  (shuffled within each block), so the population shifts gradually.
- covertype: file order (rows are spatially ordered — a known drift source).
Arrival time of the i-th record in the stream: t = i / records_per_day (days).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from erasure.data.loaders import Dataset
from erasure.utils.seeding import child_rng


@dataclass(frozen=True)
class RecordStream:
    order: np.ndarray  # record ids (rows of the Dataset) in arrival order
    t_arrival: np.ndarray  # arrival time (days) aligned with `order`
    records_per_day: float

    def arrived_by(self, t: float) -> np.ndarray:
        """Record ids that have arrived at or before time t, in arrival order."""
        return self.order[: int(np.searchsorted(self.t_arrival, t, side="right"))]

    def window(self, t: float, W: int) -> np.ndarray:
        """The last W records arrived by time t."""
        a = self.arrived_by(t)
        return a[-W:] if W < len(a) else a


def build_stream(ds: Dataset, records_per_day: float, seed: int, n_records: int | None = None) -> RecordStream:
    if records_per_day <= 0:
        raise ValueError("records_per_day must be > 0")
    rng = child_rng(seed, "stream-order")
    n = len(ds.y)
    if ds.name == "acsincome":
        blocks = [np.flatnonzero(ds.period == p) for p in np.unique(ds.period)]
    elif ds.name == "adult":
        age = ds.X[:, ds.feature_names.index("age")]
        q = np.quantile(age, [0.25, 0.5, 0.75])
        lvl = np.searchsorted(q, age, side="right")
        blocks = [np.flatnonzero(lvl == i) for i in range(4)]
    else:
        blocks = [np.arange(n)]
    order = np.concatenate([rng.permutation(b) if ds.name != "covertype" else b for b in blocks])
    if n_records is not None:
        order = order[:n_records]
    t = np.arange(len(order), dtype=float) / records_per_day
    return RecordStream(order=order.astype(np.int64), t_arrival=t, records_per_day=records_per_day)
