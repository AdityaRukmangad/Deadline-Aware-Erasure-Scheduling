"""Phase 2: estimators, P5-P8, renewal-reward model (M10)."""

import math

import numpy as np
import pytest

from erasure.experiments.run_grid import run_policy
from erasure.experiments.sim_config import parse_sim_spec
from erasure.metrics.core import compute_metrics
from erasure.policies.base import StateView
from erasure.policies.proposed import FixedKGuard, GreedyD, ProposedA, ProposedB
from erasure.stream.engine import EngineParams, simulate
from erasure.stream.estimators import EstimatorConfig, Estimators, WindowRate
from erasure.stream.events import Request, Trace
from erasure.stream.pending import PendingSet
from erasure.theory.cost_model import CostParams, cost_rate, k_star_exact
from erasure.theory.renewal import renewal_cost_rate
from erasure.traces.generators import TraceConfig, generate_trace

COST = dict(h=0.5, c_a=5.0, c_s=1.0)


def est(lam, mu=0.0, **kw):
    return Estimators(EstimatorConfig(mu_prior=mu, **kw), nominal_lam=lam)


# ---------- estimators ----------

def test_window_rate_converges_and_uses_prior_at_start():
    w = WindowRate(window=10.0, prior_rate=3.0, prior_weight=1.0)
    assert w.rate(0.0) == pytest.approx(3.0)
    for t in np.arange(0.0, 100.0, 0.25):  # 4 per day
        w.observe(float(t))
    assert w.rate(100.0) == pytest.approx(4.0, rel=0.05)


def test_window_rate_bias_and_ordering():
    w = WindowRate(window=10.0, prior_rate=2.0, bias=1.5)
    assert w.rate(0.0) == pytest.approx(3.0)
    w.observe(5.0)
    with pytest.raises(ValueError):
        w.observe(4.0)


def test_rate_tracks_burst():
    tr = generate_trace(TraceConfig(S=5, horizon=200, lam=2.0, arrival="mmpp", burst_factor=20.0, mean_burst=3.0), 1)
    e = est(2.0, lam_window=1.0)
    rates = []
    for r in tr.requests:
        e.on_request(r.t_seen)
        rates.append(e.lam.rate(r.t_seen))
    # burst-state rate here = 20 * calm rate = 7.4/day (mean kept at 2); a 1-day window should see it
    assert max(rates) > 3 * 2.0


# ---------- guarantee for every guarded policy ----------

GUARDED = [FixedKGuard(5), ProposedA(**COST), ProposedB(**COST), ProposedB(**COST, theta=0.5), GreedyD(**COST)]


@pytest.mark.parametrize("pol", GUARDED, ids=lambda p: p.name)
@pytest.mark.parametrize("seed", range(6))
def test_guarded_policies_never_violate(pol, seed):
    cfg = TraceConfig(S=10, horizon=60, lam=8.0, arrival="mmpp", burst_factor=20.0, targets="zipf",
                      deadline_tiers=((1.0, 0.5), (7.0, 0.5)), refresh_rate=0.5, refresh_until=70, arrivals_until=70)
    params = EngineParams(rho=0.05, rho_refresh=0.2, c_a=5, c_s=1, run_until=70.0)
    m = compute_metrics(simulate(generate_trace(cfg, seed), pol, params, estimators=est(8.0, 0.5)), 0.5)
    assert m["M3_sla_violation_rate"] == 0.0 and m["unresolved"] == 0.0


# ---------- P5 ----------

def test_p5_uses_exact_k_star_at_estimated_rate():
    p = CostParams(S=20, lam=2.0, **COST)
    kstar = k_star_exact(p).k  # 7
    tr = Trace(tuple(Request(i, 0.1 * i, 0.1 * i, i % 20, 100.0) for i in range(kstar)), (), 10.0, 20)
    params = EngineParams(rho=0.01, rho_refresh=0.0, c_a=5, c_s=1, run_until=200.0)
    # prior weight huge -> lam_hat stays ~2 regardless of the short burst
    res = simulate(tr, ProposedA(**COST), params, estimators=est(2.0, prior_weight=1e6))
    first = [b for b in res.retrains if b.kind == "erasure"][0]
    assert len(first.req_ids) == kstar and first.reason == "size-threshold"


def test_p5_needs_estimators():
    tr = Trace((Request(0, 0.0, 0.0, 0, 5.0),), (), 1.0, 2)
    with pytest.raises(ValueError, match="estimators"):
        simulate(tr, ProposedA(**COST), EngineParams(0.01, 0.0, 5, 1, 10.0))


# ---------- P6 hold rule ----------

def _view(deadline, now, mu, rho_refresh=0.0):
    ps = PendingSet()
    ps.add(Request(0, 0.0, 0.0, 0, deadline))
    return StateView(now=now, pending=ps, busy=False, rho=0.01, S=4, rho_refresh=rho_refresh, lam_hat=2.0, mu_hat=mu)


def test_hold_probability_formula():
    p6 = ProposedB(**COST, theta=0.9)
    assert p6.hold_probability(_view(10.0, 2.0, 0.5, rho_refresh=1.0)) == pytest.approx(1 - math.exp(-0.5 * 7.0))
    assert p6.hold_probability(_view(10.0, 2.0, 0.0)) == 0.0


def test_p6_piggybacks_more_than_p5_with_frequent_refreshes():
    """H2 direction: with >= 1 refresh per Δ, P6 has fewer erasure retrains and a higher piggyback rate."""
    cfg = TraceConfig(S=20, horizon=300, lam=4.0, deadline_tiers=((7.0, 1.0),), refresh_rate=0.5,
                      refresh_until=320, arrivals_until=320)
    params = EngineParams(rho=0.14, rho_refresh=0.5, c_a=5, c_s=1, run_until=320.0)
    p5, p6 = [], []
    for seed in range(5):
        tr = generate_trace(cfg, seed)
        p5.append(compute_metrics(simulate(tr, ProposedA(**COST), params, est(4.0, 0.5, mu_window=60.0)), 0.5))
        p6.append(compute_metrics(simulate(tr, ProposedB(**COST), params, est(4.0, 0.5, mu_window=60.0)), 0.5))
    assert np.mean([m["M5_erasure_retrains"] for m in p6]) < np.mean([m["M5_erasure_retrains"] for m in p5])
    assert np.mean([m["M6_piggyback_rate"] for m in p6]) > np.mean([m["M6_piggyback_rate"] for m in p5])
    assert all(m["M3_sla_violation_rate"] == 0 for m in p6)


def test_p6_equals_p5_without_refreshes():
    cfg = TraceConfig(S=20, horizon=100, lam=3.0, arrivals_until=110)
    params = EngineParams(rho=0.14, rho_refresh=0.5, c_a=5, c_s=1, run_until=110.0)
    tr = generate_trace(cfg, 2)
    a = compute_metrics(simulate(tr, ProposedA(**COST), params, est(3.0)), 0.5)
    b = compute_metrics(simulate(tr, ProposedB(**COST), params, est(3.0)), 0.5)
    assert a["total_cost"] == b["total_cost"]


# ---------- P7 ----------

def test_greedy_retrains_when_exposure_equals_service_cost():
    # one request at t=0, h=0.5, service = 5 + 1 = 6 -> balance at t = 12 (deadline far away)
    tr = Trace((Request(0, 0.0, 0.0, 0, 100.0),), (), 50.0, 4)
    res = simulate(tr, GreedyD(**COST), EngineParams(0.01, 0.0, 5, 1, 200.0))
    b = res.retrains[0]
    assert b.start == pytest.approx(12.0) and b.reason == "exposure-balance"


def test_greedy_guard_beats_balance():
    tr = Trace((Request(0, 0.0, 0.0, 0, 5.0),), (), 50.0, 4)
    res = simulate(tr, GreedyD(**COST), EngineParams(0.01, 0.0, 5, 1, 200.0))
    assert res.retrains[0].start == pytest.approx(5.0 - 0.02) and res.retrains[0].reason == "deadline-guard"


# ---------- M10: renewal-reward vs simulation ----------

def test_renewal_reduces_to_g_without_cap_or_refresh():
    p = CostParams(S=20, lam=2.0, **COST)
    for k in (1, 2, 7, 15):
        assert renewal_cost_rate(k, math.inf, 0.0, p)["cost_rate"] == pytest.approx(cost_rate(k, p), rel=1e-6)


@pytest.mark.parametrize("k,T,mu", [(7, 2.0, 0.0), (7, 2.0, 0.5), (12, 3.0, 0.2), (3, 0.5, 1.0), (20, 4.0, 0.1)])
def test_renewal_matches_simulation_M10(k, T, mu):
    """O1 target: analytic vs simulated cost rate within 5% (we require 3% averaged over 4 seeds)."""
    p = CostParams(S=20, lam=2.0, **COST)
    analytic = renewal_cost_rate(k, T, mu, p)["cost_rate"]
    H, rho = 10_000.0, 1e-6
    sims = []
    for seed in range(4):
        cfg = TraceConfig(S=20, horizon=H, lam=2.0, deadline_tiers=((T + 2 * rho, 1.0),), refresh_rate=mu,
                          refresh_until=H + 50, arrivals_until=H + 50)
        res = simulate(generate_trace(cfg, seed), FixedKGuard(k), EngineParams(rho, 0.0, 5, 1, H + 50))
        sims.append(compute_metrics(res, 0.5)["cost_rate"])
    assert np.mean(sims) == pytest.approx(analytic, rel=0.03)


# ---------- P8 oracle via config ----------

def test_p8_picks_cheapest_fixed_k():
    spec = parse_sim_spec({
        "S": 20, "cost": {"c_a": 5.0, "c_s": 1.0, "h": 0.5}, "rho": 0.14, "rho_refresh": 0.5,
        "trace": {"horizon": 60, "lam": 2.0, "deadline_tiers": [[7.0, 1.0]]},
        "policies": [{"id": "P8", "k_max": 15}],
    })
    tr = generate_trace(spec.trace_config(), 1)
    name, m = run_policy(spec, tr, spec.build_policies()[0])
    costs = [compute_metrics(simulate(tr, FixedKGuard(k), spec.engine_params()), 0.5)["total_cost"] for k in range(1, 16)]
    assert name == "P8-best-fixed-k" and m["P8_k"] == float(np.argmin(costs) + 1)
    assert m["total_cost"] == pytest.approx(min(costs))
