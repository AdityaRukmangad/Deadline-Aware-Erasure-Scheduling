"""Renewal-reward cost rate of the (k, T) threshold policy with deadline cap and Poisson free refreshes.

NUMERICAL IMPLEMENTATION OF SPEC P2 — the derivation and proof belong to Goat. Used for M10
(analytic vs simulated cost rate). Model (rho -> 0, single deadline Δ, refresh duration -> 0):
- A cycle opens at the first pending request (time 0 of the cycle).
- It closes at tau = min(G, T, E): G = time of the (k-1)-th further arrival ~ Erlang(k-1, lam),
  T = deadline cap (Δ - 2 rho), E ~ Exp(mu) a drift refresh (free: no retrain cost).
- Closing at G: batch of k requests; at T (before G, E): batch of 1 + N(T); at E: no cost.
- Exposure until tau: integral of (1 + N(t)) dt over the open cycle.
- After closing, the system is empty until the next arrival (mean 1/lam).
Cost rate = E[cycle cost] / (E[tau] + 1/lam).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate, stats

from erasure.theory.cost_model import CostParams, expected_shards_hit


def renewal_cost_rate(k: int, T: float, mu: float, p: CostParams) -> dict[str, float]:
    if k < 1 or T < 0 or mu < 0:
        raise ValueError("need k >= 1, T >= 0, mu >= 0")
    lam = p.lam
    if k == 1:
        cost = p.c_a + p.c_s * 1.0
        return {"cost_rate": cost * lam, "E_tau": 0.0, "P_refresh": 0.0, "E_batch": 1.0}

    def surv(t: float) -> float:  # P(N(t) < k-1) * P(no refresh by t)
        return stats.poisson.cdf(k - 2, lam * t) * math.exp(-mu * t)

    def open_size(t: float) -> float:  # E[(1 + N(t)) 1{N(t) < k-1}] * P(no refresh by t)
        n = np.arange(0, k - 1)
        return float(np.sum((1 + n) * stats.poisson.pmf(n, lam * t))) * math.exp(-mu * t)

    opts = dict(limit=200, epsabs=1e-11, epsrel=1e-10)
    e_tau = integrate.quad(surv, 0, T, **opts)[0]
    e_exposure = integrate.quad(open_size, 0, T, **opts)[0]
    p_refresh = integrate.quad(lambda t: mu * surv(t), 0, T, **opts)[0] if mu > 0 else 0.0

    # Close at G (k requests) before T and before E: E[exp(-mu G) 1{G < T}], G ~ Erlang(k-1, lam)
    erl = stats.gamma(a=k - 1, scale=1.0 / lam)
    p_full = integrate.quad(lambda t: erl.pdf(t) * math.exp(-mu * t), 0, T, **opts)[0]
    # Close at T with 1 + n requests, n < k-1, no refresh before T
    n = np.arange(0, k - 1)
    p_cap = np.zeros(k - 1) if math.isinf(T) else stats.poisson.pmf(n, lam * T) * math.exp(-mu * T)
    shard_cost = p_full * expected_shards_hit(k, p.S) + float(np.sum(p_cap * expected_shards_hit(1 + n, p.S)))
    p_retrain = p_full + float(p_cap.sum())
    batch = p_full * k + float(np.sum(p_cap * (1 + n)))

    cycle_cost = p.c_a * p_retrain + p.c_s * shard_cost + p.h * e_exposure
    return {
        "cost_rate": cycle_cost / (e_tau + 1.0 / lam),
        "E_tau": e_tau,
        "P_refresh": p_refresh,
        "P_retrain": p_retrain,
        "E_batch": batch / p_retrain if p_retrain > 0 else math.nan,
    }
