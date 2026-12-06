"""Tests for the section-4 cost model. The paper's k* claims rest on these."""

import itertools
import math

import numpy as np
import pytest

from erasure.theory.cost_model import (
    CostParams,
    cost_rate,
    expected_shards_hit,
    k_star_closed_form,
    k_star_exact,
    k_upper_bound,
)
from erasure.utils.seeding import make_rng

WORKED = CostParams(S=20, lam=2.0, h=0.5, c_a=5.0, c_s=1.0)

# 4 x 3 x 3 x 3 x 3 = 324 combinations (spec section 4, P1 numerical check)
GRID = [
    CostParams(S=S, lam=lam, h=h, c_a=c_a, c_s=c_s)
    for S, c_a, c_s, lam, h in itertools.product(
        [5, 10, 20, 50], [1.0, 5.0, 20.0], [0.0, 1.0, 5.0], [0.5, 2.0, 10.0], [0.1, 0.5, 2.0]
    )
]


# ---------- worked check (spec section 4) ----------

def test_worked_check_values():
    expected = [12.000, 7.200, 5.735, 5.105, 4.810, 4.683, 4.652, 4.683]
    got = cost_rate(np.arange(1, 9), WORKED)
    assert np.round(got, 3).tolist() == expected


def test_worked_check_optimum():
    ks = k_star_exact(WORKED)
    assert ks.k == 7 and not ks.capped
    assert ks.g == pytest.approx(4.652, abs=5e-4)
    assert 1 - ks.g / cost_rate(1, WORKED) == pytest.approx(0.61, abs=0.005)  # "~61% below immediate"


def test_worked_check_closed_form():
    assert k_star_closed_form(WORKED) == pytest.approx(7.07, abs=0.005)


# ---------- D(k) ----------

@pytest.mark.parametrize("S", [1, 2, 5, 20, 50])
def test_shards_hit_properties(S):
    ks = np.arange(0, 200)
    d = expected_shards_hit(ks, S)
    assert d[0] == 0 and d[1] == pytest.approx(1.0)
    assert np.all(np.diff(d) >= -1e-12)
    assert np.all(d <= np.minimum(ks, S) + 1e-9)


def test_shards_hit_matches_naive_formula():
    for S, k in [(20, 7), (5, 3), (50, 400)]:
        assert expected_shards_hit(k, S) == pytest.approx(S * (1 - (1 - 1 / S) ** k), rel=1e-12)


def test_shards_hit_monte_carlo():
    rng = make_rng(1)
    S, k, n = 10, 8, 20_000
    sim = np.mean([len(set(rng.integers(0, S, k))) for _ in range(n)])
    assert sim == pytest.approx(expected_shards_hit(k, S), abs=0.03)


# ---------- g(k) ----------

def test_g1_is_immediate_cost():
    for p in GRID[:20]:
        assert cost_rate(1, p) == pytest.approx(p.lam * (p.c_a + p.c_s))


def test_rejects_nonpositive_k():
    with pytest.raises(ValueError):
        cost_rate(0, WORKED)


@pytest.mark.parametrize("p", GRID, ids=lambda p: f"S{p.S}-ca{p.c_a}-cs{p.c_s}-l{p.lam}-h{p.h}")
def test_convexity_P1(p):
    """P1 numerical check: second differences of g are >= 0 on a fine real grid and on integers."""
    hi = max(10.0, 3 * k_upper_bound(p))
    k = np.linspace(0.05, hi, 4001)
    g = cost_rate(k, p)
    second = g[:-2] - 2 * g[1:-1] + g[2:]
    assert np.all(second >= -1e-9 * np.maximum(1.0, np.abs(g[1:-1])))
    ki = np.arange(1, int(hi) + 2)
    gi = cost_rate(ki, p)
    assert np.all(gi[:-2] - 2 * gi[1:-1] + gi[2:] >= -1e-9 * np.maximum(1.0, np.abs(gi[1:-1])))


# ---------- k* ----------

def test_exact_matches_brute_force_loop():
    rng = make_rng(2026)
    for _ in range(200):
        p = CostParams(
            S=int(rng.integers(1, 60)), lam=float(rng.uniform(0.1, 20)), h=float(rng.uniform(0.01, 5)),
            c_a=float(rng.uniform(0, 50)), c_s=float(rng.uniform(0, 10)),
        )
        hi = int(k_upper_bound(p)) + 5  # search past the bound to confirm it is valid
        vals = [cost_rate(k, p) for k in range(1, hi + 1)]
        assert k_star_exact(p).k == int(np.argmin(vals)) + 1


@pytest.mark.parametrize("p", GRID[::7])
def test_integer_optimum_adjacent_to_continuous_minimiser(p):
    """Consequence of P1: integer optimum is floor or ceil of the real minimiser."""
    k = np.linspace(1.0, max(2.0, k_upper_bound(p)), 200_001)
    k_real = k[np.argmin(cost_rate(k, p))]
    assert k_star_exact(p).k in {math.floor(k_real), math.ceil(k_real), max(1, math.floor(k_real))}


def test_zero_exposure_is_capped():
    p = CostParams(S=20, lam=2.0, h=0.0, c_a=5.0, c_s=1.0)
    ks = k_star_exact(p, k_max=500)
    assert ks.capped and ks.k == 500


def test_small_k_max_flags_cap():
    assert k_star_exact(WORKED, k_max=3).capped
    assert k_star_exact(WORKED, k_max=3).k == 3


def test_closed_form_invalid_region():
    p = CostParams(S=5, lam=10.0, h=1.0, c_a=5.0, c_s=1.0)  # h <= lam*c_s/S = 2
    assert k_star_closed_form(p) is None
    assert not k_star_exact(p).capped  # exact optimum still exists


@pytest.mark.parametrize(
    "kwargs",
    [dict(S=0), dict(S=2.5), dict(lam=0.0), dict(h=-1.0), dict(c_a=-0.1), dict(c_s=float("nan"))],
)
def test_invalid_params(kwargs):
    base = dict(S=20, lam=2.0, h=0.5, c_a=5.0, c_s=1.0) | kwargs
    with pytest.raises(ValueError):
        CostParams(**base)
