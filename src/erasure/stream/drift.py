"""Drift-triggered refreshes with River's ADWIN (no new drift detector; scope guard).

Prequential loop on the *refresh-only* model (D14 simplification): the deployed ensemble predicts each
arriving record; its 0/1 error goes to ADWIN; on a detected change (and at least `cooldown` days since the
last refresh) a refresh starts: all shards are rebuilt on the last W records. Predictions between refreshes
use one model, so they are computed in batch and fed to ADWIN one by one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from erasure.data.loaders import Dataset
from erasure.data.streams import RecordStream
from erasure.models.sisa import LearnerFactory, ShardedEnsemble


@dataclass
class RefreshSchedule:
    t0: float  # time the initial model is deployed (after W records have arrived)
    refresh_starts: list[float] = field(default_factory=list)
    detections: int = 0
    prequential_error: float = float("nan")


def detect_refreshes(ds: Dataset, stream: RecordStream, S: int, learner: LearnerFactory, seed: int, W: int,
                     adwin_delta: float = 0.002, cooldown: float = 1.0) -> RefreshSchedule:
    from river.drift import ADWIN

    if W > len(stream.order):
        raise ValueError("window W larger than the stream")
    t0 = float(stream.t_arrival[W - 1])
    ens = ShardedEnsemble(S=S, learner=learner, seed=seed)
    ens.fit_all(stream.window(t0, W), ds.X, ds.y)
    sched = RefreshSchedule(t0=t0)
    adwin = ADWIN(delta=adwin_delta)
    i, n = W, len(stream.order)
    errors_all = []
    last = t0
    while i < n:
        ids = stream.order[i:]
        err = (ens.predict_proba(ds.X[ids]) >= 0.5).astype(np.int8) != ds.y[ids]
        refreshed = False
        for j, e in enumerate(err):
            adwin.update(int(e))
            errors_all.append(int(e))
            t = float(stream.t_arrival[i + j])
            if adwin.drift_detected:
                sched.detections += 1
                if t - last >= cooldown:
                    sched.refresh_starts.append(t)
                    last = t
                    ens.fit_all(stream.window(t, W), ds.X, ds.y)
                    adwin = ADWIN(delta=adwin_delta)
                    i = i + j + 1
                    refreshed = True
                    break
        if not refreshed:
            break
    sched.prequential_error = float(np.mean(errors_all)) if errors_all else float("nan")
    return sched
