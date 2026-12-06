"""Real-training harness on a small synthetic dataset (fast): stream order, request targeting, replay M9, calibration."""

import numpy as np
import pytest

from erasure.data.loaders import Dataset
from erasure.data.streams import build_stream
from erasure.experiments.real_harness import RealSpec, calibrate, make_requests, replay, window_at
from erasure.models.sisa import shard_of
from erasure.policies.baselines import Immediate, LazyDeadline
from erasure.stream.engine import EngineParams, simulate
from erasure.stream.events import Trace
from erasure.utils.seeding import make_rng


def _ds(n=1500):
    rng = make_rng(0)
    X = rng.normal(size=(n, 5)).astype(np.float32)
    y = (X[:, 0] + rng.normal(scale=0.7, size=n) > 0).astype(np.int8)
    return Dataset("synthetic", X, y, np.zeros(n, dtype=np.int32), [f"f{i}" for i in range(5)])


SPEC = RealSpec(dataset="synthetic", dataset_kwargs={}, records_per_day=50.0, n_records=None, W=400, S=5,
                learner="lr", adwin_delta=0.002, cooldown=1.0, req_rate=3.0, delta=3.0, rho=0.05, rho_refresh=0.2,
                c_a=5.0, c_s=1.0, h=0.5, policies=[], estimator={})


def test_stream_times_and_windows():
    st = build_stream(_ds(), 50.0, seed=1)
    assert np.all(np.diff(st.t_arrival) > 0) and len(np.unique(st.order)) == len(st.order)
    w = st.window(10.0, 100)
    assert len(w) == 100 and np.array_equal(w, st.arrived_by(10.0)[-100:])


def test_requests_target_records_in_deployed_window_once():
    st = build_stream(_ds(), 50.0, seed=1)
    refreshes, t0 = [12.0, 20.0], 8.0
    reqs = make_requests(st, refreshes, t0, SPEC, seed=3)
    assert len({r.req_id for r in reqs}) == len(reqs) > 20
    for r in reqs:
        assert r.req_id in set(window_at(st, refreshes, t0, r.t_event, SPEC.W).tolist())
        assert r.shard == int(shard_of(np.array([r.req_id]), SPEC.S, 3)[0])


@pytest.mark.parametrize("policy", [Immediate(), LazyDeadline()])
def test_replay_erases_every_request_m9(policy):
    ds = _ds()
    st = build_stream(ds, 50.0, seed=2)
    t0, refreshes = float(st.t_arrival[SPEC.W - 1]), [14.0, 22.0]
    reqs = make_requests(st, refreshes, t0, SPEC, seed=2)
    horizon = float(st.t_arrival[-1])
    trace = Trace(tuple(reqs), tuple(refreshes), horizon, SPEC.S)
    res = simulate(trace, policy, EngineParams(SPEC.rho, SPEC.rho_refresh, 5, 1, horizon + 5))
    out = replay(ds, st, res, reqs, t0, SPEC, seed=2)["metrics"]
    assert out["M9_failures"] == 0
    assert out["M9_checks_retrain"] + out["M9_checks_refresh-excluded"] + out["M9_checks_refresh-window"] >= 2 * len(
        [o for o in res.outcomes.values() if o.via])
    assert 0.5 < out["M8_prequential_accuracy"] <= 1.0


def test_calibration_recovers_linear_costs():
    rng = make_rng(4)
    costs = [(k, 0.3 + 0.05 * k + rng.normal(0, 0.001), 100 + 900 * k) for k in rng.integers(1, 10, 50)]
    cal = calibrate(costs)
    assert cal["cpu_s"]["c_a"] == pytest.approx(0.3, abs=0.01) and cal["cpu_s"]["c_s"] == pytest.approx(0.05, abs=0.002)
    assert cal["sample_passes"]["c_s"] == pytest.approx(900)
