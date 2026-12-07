"""Exact MDP (item 3): agrees with the renewal formula for threshold policies; the optimum is never worse."""

import math

import pytest

from erasure.theory.cost_model import CostParams, cost_rate
from erasure.theory.mdp import MDPSpec, extrapolated, solve, threshold_policy
from erasure.theory.renewal import renewal_curve

P = CostParams(S=3, lam=1.0, h=0.5, c_a=2.0, c_s=0.5)


@pytest.mark.parametrize("T,mu,k", [(2.0, 0.0, 2), (2.0, 0.5, 3), (4.0, 0.3, 4)])
def test_threshold_policy_matches_renewal(T, mu, k):
    _, _, ext = extrapolated(P, T, mu, 40, 14, lambda s: threshold_policy(s, k))
    assert ext == pytest.approx(renewal_curve(14, T, mu, P)[k - 1], rel=5e-3)


def test_optimum_not_worse_than_any_threshold():
    spec = MDPSpec(P, 3.0, 0.4, dt=3.0 / 60, N=14)
    opt = solve(spec).cost_rate
    for k in range(1, 15):
        assert opt <= solve(spec, threshold_policy(spec, k)).cost_rate + 1e-9


def test_dt_too_large_rejected():
    with pytest.raises(ValueError, match="dt too large"):
        solve(MDPSpec(P, 2.0, 0.5, dt=1.0, N=8))


def test_no_deadline_no_refresh_reduces_to_g():
    # with a very long cap the k-threshold cost tends to g(k)
    spec = MDPSpec(P, 40.0, 0.0, dt=0.05, N=14)
    k = 3
    assert solve(spec, threshold_policy(spec, k)).cost_rate == pytest.approx(cost_rate(k, P), rel=0.02)
    _ = math
