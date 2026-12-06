"""Properties over random traces: deadline guarantee, simulation-vs-theory, determinism, trace statistics."""

import numpy as np
import pytest

from erasure.metrics.core import compute_metrics
from erasure.policies.baselines import Immediate, LazyDeadline, Periodic, PiggybackOnly, SizeThreshold
from erasure.stream.engine import EngineParams, simulate
from erasure.theory.cost_model import CostParams, cost_rate
from erasure.traces.generators import TraceConfig, generate_trace


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("arrival", ["poisson", "mmpp"])
def test_lazy_deadline_never_violates(seed, arrival):
    """D1 guarantee: guard at deadline - 2*rho meets every deadline under capacity 1 (no late arrivals)."""
    cfg = TraceConfig(S=10, horizon=60, lam=8.0, arrival=arrival, burst_factor=20.0,
                      deadline_tiers=((1.0, 0.5), (7.0, 0.5)), refresh_rate=0.3, refresh_until=70)
    params = EngineParams(rho=0.05, rho_refresh=0.2, c_a=5, c_s=1, run_until=70.0)
    m = compute_metrics(simulate(generate_trace(cfg, seed), LazyDeadline(), params), h=0.5)
    assert m["M3_sla_violation_rate"] == 0.0 and m["unresolved"] == 0.0


def test_piggyback_only_violates_with_rare_refreshes():
    cfg = TraceConfig(S=10, horizon=60, lam=2.0, refresh_rate=0.05, refresh_until=70)
    params = EngineParams(rho=0.05, rho_refresh=0.2, c_a=5, c_s=1, run_until=70.0)
    m = compute_metrics(simulate(generate_trace(cfg, 0), PiggybackOnly(), params), h=0.5)
    assert m["M3_sla_violation_rate"] > 0.3


@pytest.mark.parametrize("k", [1, 3, 7, 12])
def test_size_threshold_matches_g_of_k(k):
    """Early M10 check: simulated cost rate of P2(k) ~ g(k) (rho -> 0, no refresh, long horizon, cool-down)."""
    S, lam, h, c_a, c_s, H = 20, 2.0, 0.5, 5.0, 1.0, 20_000.0
    cfg = TraceConfig(S=S, horizon=H, lam=lam, deadline_tiers=((1e6, 1.0),), arrivals_until=H + 200)
    params = EngineParams(rho=1e-9, rho_refresh=0.0, c_a=c_a, c_s=c_s, run_until=H + 200)
    m = compute_metrics(simulate(generate_trace(cfg, 11), SizeThreshold(k=k), params), h=h)
    theory = cost_rate(k, CostParams(S=S, lam=lam, h=h, c_a=c_a, c_s=c_s))
    assert m["cost_rate"] == pytest.approx(theory, rel=0.03)


def test_cooldown_removes_tail_starvation():
    """Without cool-down the last < k requests starve; with it P2 has no violations when k/lam << Δ."""
    base = dict(S=20, horizon=180, lam=2.0, deadline_tiers=((7.0, 1.0),))
    params = EngineParams(rho=0.14, rho_refresh=0.5, c_a=5, c_s=1, run_until=188.0)
    starved = compute_metrics(simulate(generate_trace(TraceConfig(**base), 0), SizeThreshold(k=7), params), 0.5)
    cooled = compute_metrics(simulate(generate_trace(TraceConfig(**base, arrivals_until=188.0), 0), SizeThreshold(k=7), params), 0.5)
    assert starved["M3_sla_violation_rate"] > 0
    assert cooled["M3_sla_violation_rate"] < starved["M3_sla_violation_rate"]


def test_determinism_same_seed_same_metrics():
    cfg = TraceConfig(S=10, horizon=30, lam=3.0, arrival="mmpp", targets="zipf", late_prob=0.1, late_mean=0.5,
                      refresh_rate=0.2, refresh_until=40)
    params = EngineParams(rho=0.1, rho_refresh=0.3, c_a=5, c_s=1, run_until=40.0)
    for pol in (Immediate(), Periodic(T=2.0), SizeThreshold(k=5), LazyDeadline(), PiggybackOnly()):
        a = compute_metrics(simulate(generate_trace(cfg, 5), pol, params), 0.5)
        b = compute_metrics(simulate(generate_trace(cfg, 5), pol, params), 0.5)
        assert a == b


def test_immediate_has_lowest_exposure_highest_cost_vs_lazy():
    cfg = TraceConfig(S=20, horizon=100, lam=2.0, refresh_until=110)
    params = EngineParams(rho=0.14, rho_refresh=0.5, c_a=5, c_s=1, run_until=110.0)
    tr = generate_trace(cfg, 3)
    p0 = compute_metrics(simulate(tr, Immediate(), params), 0.5)
    p3 = compute_metrics(simulate(tr, LazyDeadline(), params), 0.5)
    assert p0["M1_compute"] > p3["M1_compute"]
    assert p0["M4_exposure_integral"] < p3["M4_exposure_integral"]


# ---------- trace generator ----------

def test_poisson_rate_and_uniform_targets():
    tr = generate_trace(TraceConfig(S=10, horizon=5000, lam=4.0), 1)
    assert len(tr.requests) / 5000 == pytest.approx(4.0, rel=0.02)
    counts = np.bincount([r.shard for r in tr.requests], minlength=10) / len(tr.requests)
    assert np.allclose(counts, 0.1, atol=0.01)


def test_mmpp_mean_rate_and_burstiness():
    cfg = TraceConfig(S=5, horizon=20_000, lam=4.0, arrival="mmpp", burst_factor=20.0)
    tr = generate_trace(cfg, 2)
    assert len(tr.requests) / cfg.horizon == pytest.approx(4.0, rel=0.05)
    daily = np.bincount(np.floor([r.t_event for r in tr.requests]).astype(int))
    assert daily.var() / daily.mean() > 3  # overdispersed vs Poisson (ratio 1)


def test_zipf_skew_and_tiers_and_lateness():
    cfg = TraceConfig(S=10, horizon=3000, lam=4.0, targets="zipf", zipf_s=1.1,
                      deadline_tiers=((1.0, 0.3), (30.0, 0.7)), late_prob=0.2, late_mean=0.5)
    tr = generate_trace(cfg, 4)
    shards = np.bincount([r.shard for r in tr.requests], minlength=10)
    assert shards[0] > 3 * shards[9]
    assert np.mean([r.delta == 1.0 for r in tr.requests]) == pytest.approx(0.3, abs=0.02)
    late = np.array([r.t_seen > r.t_event for r in tr.requests])
    assert late.mean() == pytest.approx(0.2, abs=0.02)


def test_changing_targets_keeps_arrival_times():
    a = generate_trace(TraceConfig(S=10, horizon=50, lam=3.0, targets="uniform"), 9)
    b = generate_trace(TraceConfig(S=10, horizon=50, lam=3.0, targets="zipf"), 9)
    assert [r.t_event for r in a.requests] == [r.t_event for r in b.requests]
