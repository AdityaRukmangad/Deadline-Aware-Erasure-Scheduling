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


def test_hold_rule_mechanism_static_k():
    """Mechanism check (not a paper hypothesis): with the static k rule, the hold rule lowers erasure
    retrains and raises the piggyback rate when refreshes are frequent."""
    cfg = TraceConfig(S=20, horizon=300, lam=4.0, deadline_tiers=((7.0, 1.0),), refresh_rate=0.5,
                      refresh_until=320, arrivals_until=320)
    params = EngineParams(rho=0.14, rho_refresh=0.5, c_a=5, c_s=1, run_until=320.0)
    p5, p6 = [], []
    for seed in range(5):
        tr = generate_trace(cfg, seed)
        p5.append(compute_metrics(simulate(tr, ProposedA(**COST, k_rule="static"), params, est(4.0, 0.5)), 0.5))
        p6.append(compute_metrics(simulate(tr, ProposedB(**COST, k_rule="static"), params, est(4.0, 0.5)), 0.5))
    assert np.mean([m["M5_erasure_retrains"] for m in p6]) < np.mean([m["M5_erasure_retrains"] for m in p5])
    assert np.mean([m["M6_piggyback_rate"] for m in p6]) > np.mean([m["M6_piggyback_rate"] for m in p5])
    assert all(m["M3_sla_violation_rate"] == 0 for m in p6)


def test_renewal_k_rule_uses_refresh_rate():
    """D10: with refreshes, the renewal rule waits for larger batches than the static rule."""
    from erasure.policies.proposed import k_star_for
    ps = PendingSet()
    ps.add(Request(0, 0.0, 0.0, 0, 7.0))
    view = StateView(now=0.0, pending=ps, busy=False, rho=0.14, S=20, lam_hat=2.0, mu_hat=0.3)
    assert k_star_for(view, 0.5, 5.0, 1.0, 10_000, "static") == 7
    assert k_star_for(view, 0.5, 5.0, 1.0, 10_000, "renewal") == 13
    view.mu_hat = 0.0
    assert k_star_for(view, 0.5, 5.0, 1.0, 10_000, "renewal") == 7  # cap at 6.72 days does not bind for k=7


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

def test_closed_form_curve_matches_quadrature():
    from erasure.theory.renewal import renewal_curve
    p = CostParams(S=20, lam=2.0, **COST)
    for T in (0.5, 2.0, 6.72, math.inf):
        for mu in (0.0, 0.1, 0.5, 2.0):
            ref = [renewal_cost_rate(k, T, mu, p)["cost_rate"] for k in range(1, 25)]
            assert np.allclose(renewal_curve(24, T, mu, p), ref, rtol=1e-9)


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


# ---------- tuning, P*, adversarial, P9 ----------

from erasure.policies.mla import MLAOnlTree, quasi_root_maturity  # noqa: E402
from erasure.theory.adversarial import AdversarialSetting, adversarial_search  # noqa: E402
from erasure.theory.offline import brute_force_optimum, offline_optimum, online_full_cost  # noqa: E402
from erasure.utils.seeding import make_rng  # noqa: E402


def test_tuning_uses_tuning_traces_and_picks_cheapest_feasible():
    from erasure.experiments.run_grid import tune_policies
    spec = parse_sim_spec({
        "S": 20, "cost": {"c_a": 5.0, "c_s": 1.0, "h": 0.5}, "rho": 0.14, "rho_refresh": 0.5,
        "trace": {"horizon": 60, "lam": 2.0, "deadline_tiers": [[7.0, 1.0]]},
        "policies": [{"id": "P2", "k": 7, "tune": {"k": [1, 4, 7, 40]}}, {"id": "P3"}],
    })
    traces = [generate_trace(spec.trace_config(), s) for s in (101, 102)]
    chosen = tune_policies(spec, traces)
    assert chosen[1]["tuned"] == [] and chosen[0]["tuned"] == ["k"]
    feasible = [s for s in chosen[0]["scores"] if s["violation_rate"] == 0]
    assert chosen[0]["kwargs"]["k"] == min(feasible, key=lambda s: s["total_cost"])["kwargs"]["k"]


def _tiny_trace(rng, n, S):
    ts = np.sort(rng.uniform(0, 5, n))
    reqs = tuple(Request(i, float(ts[i]), float(ts[i]), int(rng.integers(0, S)), float(rng.uniform(1.5, 4)))
                 for i in range(n))
    return Trace(reqs, tuple(sorted(float(x) for x in rng.uniform(0, 8, int(rng.integers(0, 3))))), 5.0, S)


def test_offline_milp_equals_brute_force_and_lp_is_lower_bound():
    rng = make_rng(0)
    for _ in range(40):
        tr = _tiny_trace(rng, int(rng.integers(1, 7)), int(rng.integers(1, 4)))
        bf = brute_force_optimum(tr, 0.2, 0.3, 5, 1, 0.5)
        exact = offline_optimum(tr, 0.2, 0.3, 5, 1, 0.5)
        lp = offline_optimum(tr, 0.2, 0.3, 5, 1, 0.5, relax=True)
        assert exact.exact and exact.value == pytest.approx(bf, abs=1e-6)
        assert lp.value <= exact.value + 1e-6


def test_no_online_policy_beats_offline_optimum():
    rng = make_rng(1)
    params = EngineParams(rho=0.2, rho_refresh=0.3, c_a=5, c_s=1, run_until=20.0)
    for _ in range(25):
        tr = _tiny_trace(rng, int(rng.integers(1, 9)), int(rng.integers(1, 4)))
        opt = offline_optimum(tr, 0.2, 0.3, 5, 1, 0.5)
        for pol in (GreedyD(**COST), FixedKGuard(2), MLAOnlTree(**COST)):
            alg = online_full_cost(simulate(tr, pol, params), 0.5, opt.excluded)
            assert alg >= opt.value - 1e-6


def test_greedy_is_2_competitive_on_tcp_ack_case():
    """Known result (Dooly-Goldman-Scott): greedy is 2-competitive for TCP acknowledgement
    (c_s = 0, no binding deadline, rho -> 0). The search must not exceed 2 and should approach it."""
    st = AdversarialSetting(S=1, delta=1e6, rho=1e-9, rho_refresh=0.0, c_a=5, c_s=0, h=0.5, n_max=6)
    best = adversarial_search(lambda: GreedyD(h=0.5, c_a=5, c_s=0), st, seed=1, restarts=3, steps=80)
    assert 1.5 < best["ratio"] <= 2.0 + 1e-6


def test_maturity_single_shard_matches_greedy_balance():
    # one shard, one request at t=0: mature when h*tau - c_s = c_a -> tau = (c_a + c_s)/h = 12
    assert quasi_root_maturity({0: (1, 0.0, 100.0)}, 0.5, 5.0, 1.0) == pytest.approx(12.0)


def test_maturity_matches_numeric_root():
    rng = make_rng(3)
    for _ in range(50):
        stats = {v: (int(rng.integers(1, 5)), 0.0, 99.0) for v in range(int(rng.integers(1, 6)))}
        stats = {v: (n, float(n * rng.uniform(0, 3)), d) for v, (n, _, d) in stats.items()}
        M = quasi_root_maturity(stats, 0.5, 5.0, 1.0)
        f = lambda t: sum(max(0.0, 0.5 * (n * t - A) - 1.0) for n, A, _ in stats.values()) - 5.0  # noqa: E731
        assert abs(f(M)) < 1e-9 and f(M - 1e-6) < 0


@pytest.mark.parametrize("seed", range(4))
def test_p9_never_violates(seed):
    cfg = TraceConfig(S=10, horizon=60, lam=8.0, arrival="mmpp", burst_factor=20.0, targets="zipf",
                      deadline_tiers=((1.0, 0.5), (7.0, 0.5)), refresh_rate=0.5, refresh_until=70, arrivals_until=70)
    params = EngineParams(rho=0.05, rho_refresh=0.2, c_a=5, c_s=1, run_until=70.0)
    m = compute_metrics(simulate(generate_trace(cfg, seed), MLAOnlTree(**COST), params), 0.5)
    assert m["M3_sla_violation_rate"] == 0.0 and m["unresolved"] == 0.0


# ---------- D13 hybrid trigger ----------

def test_hybrid_fires_on_exposure_before_k():
    # 2 requests (k* = 7 at λ̂ = 2): exposure balance 0.5*(2t - 0 - 0.1) = 5 + 1 -> t = 6.05 < guard 100 - 0.02
    tr = Trace((Request(0, 0.0, 0.0, 0, 100.0), Request(1, 0.1, 0.1, 0, 100.0)), (), 10.0, 20)
    params = EngineParams(rho=0.01, rho_refresh=0.0, c_a=5, c_s=1, run_until=200.0)
    hyb = simulate(tr, ProposedA(**COST), params, estimators=est(2.0, prior_weight=1e6))
    cnt = simulate(tr, ProposedA(**COST, trigger="count"), params, estimators=est(2.0, prior_weight=1e6))
    assert hyb.retrains[0].reason == "exposure-balance" and hyb.retrains[0].start == pytest.approx(6.05)
    assert cnt.retrains[0].reason == "deadline-guard"


def test_bad_trigger_rejected():
    tr = Trace((Request(0, 0.0, 0.0, 0, 5.0),), (), 1.0, 2)
    with pytest.raises(ValueError, match="trigger"):
        simulate(tr, ProposedA(**COST, trigger="bogus"), EngineParams(0.01, 0.0, 5, 1, 10.0), estimators=est(1.0))
