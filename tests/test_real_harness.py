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
                c_a=5.0, c_s=1.0, h=0.5, policies=[], estimator={}, pipeline={}, threads=1, energy={})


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


def test_pipeline_retrain_matches_in_memory_fit_and_times_steps():
    from erasure.models.pipeline import PipelineConfig, RetrainPipeline
    from erasure.models.sisa import ShardedEnsemble, make_learner
    ds = _ds()
    ids = np.arange(800)
    a = ShardedEnsemble(S=4, learner=make_learner("lr"), seed=5)
    b = ShardedEnsemble(S=4, learner=make_learner("lr"), seed=5)
    a.fit_all(ids, ds.X, ds.y)
    b.fit_all(ids, ds.X, ds.y)
    members = {1: a.members[1][5:], 3: a.members[3][2:]}
    pipe = RetrainPipeline(a, ds.X, ds.y, PipelineConfig(load_from_disk=True, validate_n=200, deploy=True))
    st = pipe.retrain(members, ids)
    for s, m in members.items():
        b.fit_shard(s, m, ds.X, ds.y)
        assert np.array_equal(a.members[s], b.members[s])
    assert np.array_equal(a.predict_proba(ds.X[:300]), b.predict_proba(ds.X[:300]))  # disk path is exact
    assert st.n_shards == 2 and st.fit > 0 and st.validate > 0 and st.deploy > 0 and st.load > 0
    pipe.close()


def test_adwin_consistency_finds_known_change_point():
    from erasure.experiments.real_harness import adwin_consistency
    rng = make_rng(9)
    times = np.arange(4000) / 100.0  # 40 days
    err = np.where(times < 20.0, rng.random(4000) < 0.1, rng.random(4000) < 0.5).astype(np.int8)
    out = adwin_consistency(err, times, refreshes=[20.0], t0=0.0, delta=0.002, cooldown=1.0)
    assert out["D14_segments"] == 1.0 and out["D14_missed"] == 0.0  # one segment per scheduled refresh
    assert out["D14_mean_abs_shift_days"] < 2.0  # detected within ~2 days of the true change at t = 20


def test_m10_out_of_sample_uses_only_fit_policies():
    from erasure.experiments.real_harness import m10_out_of_sample
    lin = lambda k: (k, 0.2 + 0.1 * k, 0.0, 0.0)  # noqa: E731
    costs = {"P0-immediate": [lin(1)] * 10, "P3-lazy": [lin(k) for k in (3, 5, 8, 2)], "P5-x": [lin(4), lin(6)]}
    out = m10_out_of_sample(costs, ("P0", "P3"))
    assert set(out["policies"]) == {"P5-x"}
    assert out["policies"]["P5-x"]["rel_error"] == pytest.approx(0.0, abs=1e-9)
