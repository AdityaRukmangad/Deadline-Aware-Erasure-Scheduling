"""Renewal-reward cost rate of the (k, T) threshold policy with deadline cap and Poisson free refreshes.

NUMERICAL IMPLEMENTATION OF SPEC P2 — the derivation and proof belong to Goat. Used for M10
(analytic vs simulated) and, per D10, to choose k* inside P5/P6. Model (rho -> 0, refresh duration -> 0):
- A cycle opens at the first pending request (cycle time 0).
- It closes at tau = min(G, T, E): G = time of the (k-1)-th further arrival ~ Erlang(k-1, lam),
  T = deadline cap (Δ - 2 rho), E ~ Exp(mu) a drift refresh (free: no retrain cost).
- Closing at G: batch of k requests; at T (before G, E): batch of 1 + N(T); at E: no retrain cost.
- Exposure until tau: integral of (1 + N(t)) dt over the open cycle.
- After closing, the system is empty until the next arrival (mean 1/lam).
Cost rate = E[cycle cost] / (E[tau] + 1/lam).

Closed forms (a = lam + mu, Gc(n, x) = regularised lower incomplete gamma P(n, x)):
  int_0^T P(N(t) = n) e^{-mu t} dt = (lam^n / a^{n+1}) Gc(n+1, aT)
  E[e^{-mu G} 1{G < T}]            = (lam / a)^{k-1} Gc(k-1, aT)
Sums over n = 0..k-2 are cumulative, so the whole curve k = 1..K costs O(K).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate, special, stats

from erasure.theory.cost_model import CostParams, expected_shards_hit


def renewal_curve(K: int, T: float, mu: float, p: CostParams) -> np.ndarray:
    """Cost rate for k = 1..K (index k-1)."""
    if K < 1 or T < 0 or mu < 0:
        raise ValueError("need K >= 1, T >= 0, mu >= 0")
    lam, a = p.lam, p.lam + mu
    n = np.arange(0, max(K - 1, 1), dtype=float)  # n = 0..K-2
    log_w = n * math.log(lam / a) - math.log(a)  # log(lam^n / a^{n+1})
    gc_n1 = np.ones_like(n) if math.isinf(T) else special.gammainc(n + 1, a * T)
    term = np.exp(log_w) * gc_n1  # int P(N=n) e^{-mu t}
    if math.isinf(T):
        cap = np.zeros_like(n)
    else:
        cap = stats.poisson.pmf(n, lam * T) * math.exp(-mu * T)  # P(N(T)=n, no refresh by T)
    # cumulative over n <= k-2  ->  index k-2
    cs_tau = np.cumsum(term)
    cs_exp = np.cumsum((1 + n) * term)
    cs_cap = np.cumsum(cap)
    cs_cap_sh = np.cumsum(cap * expected_shards_hit(1 + n, p.S))

    out = np.empty(K)
    out[0] = lam * (p.c_a + p.c_s)  # k = 1: retrain at every arrival
    if K == 1:
        return out
    k = np.arange(2, K + 1, dtype=float)
    idx = (k - 2).astype(int)
    e_tau, e_exp = cs_tau[idx], cs_exp[idx]
    gc_full = np.ones_like(k) if math.isinf(T) else special.gammainc(k - 1, a * T)
    p_full = np.exp((k - 1) * math.log(lam / a)) * gc_full
    p_cap = cs_cap[idx]
    shard = p_full * expected_shards_hit(k, p.S) + cs_cap_sh[idx]
    cycle = p.c_a * (p_full + p_cap) + p.c_s * shard + p.h * e_exp
    out[1:] = cycle / (e_tau + 1.0 / lam)
    return out


def renewal_k_star(T: float, mu: float, p: CostParams, k_max: int = 2000) -> int:
    """argmin_k of the renewal cost rate. Exhaustive (no unimodality assumed) up to a bound past which the
    deadline cap almost surely binds first (k > 1 + lam*T + 6 sqrt(lam*T) + 10), so larger k change nothing."""
    if math.isinf(T):
        from erasure.theory.cost_model import k_upper_bound

        K = int(min(k_max, max(2, math.floor(k_upper_bound(p))))) if p.h > 0 else k_max
    else:
        m = p.lam * T
        K = int(min(k_max, math.ceil(1 + m + 6 * math.sqrt(m) + 10)))
    return int(np.argmin(renewal_curve(K, T, mu, p))) + 1


def renewal_cost_rate(k: int, T: float, mu: float, p: CostParams) -> dict[str, float]:
    """Reference implementation by numerical quadrature (kept to cross-check renewal_curve)."""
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

    erl = stats.gamma(a=k - 1, scale=1.0 / lam)
    p_full = integrate.quad(lambda t: erl.pdf(t) * math.exp(-mu * t), 0, T, **opts)[0]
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
