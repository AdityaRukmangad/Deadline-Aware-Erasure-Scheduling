"""Engine semantics D1, D2/D7, D3/D9 on hand-built traces."""

import math

import pytest

from erasure.metrics.core import compute_metrics
from erasure.policies.baselines import Immediate, LazyDeadline, Periodic, PiggybackOnly, SizeThreshold
from erasure.stream.engine import EngineParams, simulate
from erasure.stream.events import Request, Trace

P = EngineParams(rho=1.0, rho_refresh=2.0, c_a=5.0, c_s=1.0, run_until=100.0)


def req(i, t, shard=0, delta=10.0, seen=None):
    return Request(req_id=i, t_event=t, t_seen=t if seen is None else seen, shard=shard, delta=delta)


def trace(reqs, refreshes=(), S=4):
    return Trace(requests=tuple(reqs), refresh_starts=tuple(refreshes), horizon=50.0, S=S)


def test_single_request_immediate():
    res = simulate(trace([req(0, 1.0)]), Immediate(), P)
    o = res.outcomes[0]
    assert o.erased_at == pytest.approx(2.0) and o.via == "erasure"
    assert res.retrains[0].cost == pytest.approx(6.0)


def test_capacity_one_queues_second_retrain():
    # D1: second request arrives while the first retrain runs; its retrain starts at t = 1 + rho.
    res = simulate(trace([req(0, 1.0, shard=0), req(1, 1.5, shard=1)]), Immediate(), P)
    assert res.outcomes[0].erased_at == pytest.approx(2.0)
    assert res.outcomes[1].erased_at == pytest.approx(3.0)
    assert [r.start for r in res.retrains] == pytest.approx([1.0, 2.0])


def test_immediate_retrains_oldest_shard_only():
    # D9: at t=1 pending = {req1 (shard 1, t=0.2), req2 (shard 0, t=0.4)}; oldest is req1.
    res = simulate(trace([req(0, 0.0, shard=0), req(1, 0.2, shard=1), req(2, 0.4, shard=0)]), Immediate(), P)
    assert [(r.shards, r.req_ids) for r in res.retrains] == [((0,), (0,)), ((1,), (1,)), ((0,), (2,))]


def test_shard_coverage_cost():
    res = simulate(trace([req(i, 0.1 * i, shard=s) for i, s in enumerate([0, 1, 1, 3])]), SizeThreshold(k=4), P)
    assert len(res.retrains) == 1
    assert res.retrains[0].shards == (0, 1, 3)
    assert res.retrains[0].cost == pytest.approx(5.0 + 3 * 1.0)


def test_refresh_clears_snapshot_at_start_and_erases_at_end():
    # D2: req0 pending at refresh start (t=3) -> erased at 3 + rho_refresh; req1 arrives after -> stays pending.
    res = simulate(trace([req(0, 1.0), req(1, 4.0)], refreshes=[3.0]), PiggybackOnly(), P)
    assert res.outcomes[0].via == "refresh" and res.outcomes[0].erased_at == pytest.approx(5.0)
    assert math.isnan(res.outcomes[1].erased_at)


def test_refresh_does_not_touch_inflight_retrain():
    # D7: retrain of req0 runs [1, 2]; refresh at 1.5 snapshots only what is pending (nothing).
    res = simulate(trace([req(0, 1.0)], refreshes=[1.5]), Immediate(), P)
    assert res.outcomes[0].via == "erasure" and res.outcomes[0].erased_at == pytest.approx(2.0)
    refresh = [r for r in res.retrains if r.kind == "refresh"][0]
    assert refresh.req_ids == () and refresh.cost == pytest.approx(5.0 + 4 * 1.0)


def test_late_arrival_classification():
    # D9: seen at 9.5, deadline 10, rho 1 -> infeasible even if idle -> late arrival, excluded from M3.
    res = simulate(trace([req(0, 0.0, seen=9.5), req(1, 0.0)]), Immediate(), P)
    assert res.outcomes[0].late_arrival and not res.outcomes[1].late_arrival
    m = compute_metrics(res, h=0.5)
    assert m["M3_sla_violation_rate"] == 0.0
    assert m["M3_late_arrival_rate"] == pytest.approx(0.5)
    assert m["M3_late_arrival_violations"] == 1.0


def test_lazy_deadline_waits_until_guard():
    # D1 guard: earliest deadline 10 -> start at 10 - 2*rho = 8; both requests batched.
    res = simulate(trace([req(0, 0.0), req(1, 3.0, shard=2)]), LazyDeadline(), P)
    assert len(res.retrains) == 1
    assert res.retrains[0].start == pytest.approx(8.0) and res.retrains[0].reason == "deadline-guard"
    assert res.outcomes[1].erased_at == pytest.approx(9.0)


def test_periodic_ticks():
    res = simulate(trace([req(0, 0.5), req(1, 2.5)]), Periodic(T=2.0), P)
    assert [r.start for r in res.retrains] == pytest.approx([2.0, 4.0])


def test_piggyback_only_without_refresh_never_erases():
    res = simulate(trace([req(0, 1.0)]), PiggybackOnly(), P)
    m = compute_metrics(res, h=0.5)
    assert m["unresolved"] == 1.0 and m["M3_sla_violation_rate"] == 1.0
    assert m["M4_exposure_integral"] == pytest.approx(99.0)  # censored at run_until


def test_ledger_complete_for_resolved_requests():
    res = simulate(trace([req(0, 1.0), req(1, 2.0, shard=1)], refreshes=[1.5]), SizeThreshold(k=1), P)
    assert res.ledger.completeness() == 1.0
    for kinds in res.ledger.lifecycle().values():
        assert kinds[:2] == ["received", "seen"] and "scheduled" in kinds and kinds[-1] == "erased"


def test_hand_computed_metrics():
    # Two requests on one shard at t=0 and t=1, k=2 -> one retrain at t=1, done at t=2.
    res = simulate(trace([req(0, 0.0), req(1, 1.0)]), SizeThreshold(k=2), P)
    m = compute_metrics(res, h=0.5)
    assert m["M1_compute"] == pytest.approx(6.0)
    assert m["M4_exposure_integral"] == pytest.approx(2.0 + 1.0)
    assert m["M2_latency_mean"] == pytest.approx(1.5) and m["M2_latency_max"] == pytest.approx(2.0)
    assert m["total_cost"] == pytest.approx(6.0 + 0.5 * 3.0)
    assert m["M5_erasure_retrains"] == 1.0 and m["M5_retrains_size-threshold"] == 1.0


def test_refresh_leaves_requests_it_would_finish_late():
    # D2 clarified. rho=0.2, refresh at t=1 ends at 3. req0 deadline 2.5 < 3 -> stays pending;
    # P3 guard fires at 2.5 - 0.4 = 2.1 -> erased by retrain at 2.3. req1 (deadline 20.5) rides the refresh.
    p = EngineParams(rho=0.2, rho_refresh=2.0, c_a=5.0, c_s=1.0, run_until=100.0)
    res = simulate(trace([req(0, 0.0, delta=2.5), req(1, 0.5, delta=20.0, shard=1)], refreshes=[1.0]), LazyDeadline(), p)
    assert res.outcomes[0].via == "erasure" and res.outcomes[0].erased_at == pytest.approx(2.3)
    assert res.outcomes[1].via == "refresh" and res.outcomes[1].erased_at == pytest.approx(3.0)
