"""Unconstrained threshold-k cost model (PROJECT_SPEC section 4).

S shards; requests arrive Poisson(lam) per day, each to a uniform random shard.
A retrain triggered at the k-th pending request costs c_a + c_s * D(k) and exposure costs
h per request per day pending. Cycle length k/lam days.

    D(k) = S * (1 - (1 - 1/S)^k)
    g(k) = [c_a + c_s*D(k) + h*k*(k-1)/(2*lam)] / (k/lam)      (cost per day)

k* is always found by exact integer minimisation. The closed form is an approximation for
explanation only (spec: up to ~100% error when k* is not << S).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DEFAULT_K_MAX = 1_000_000


@dataclass(frozen=True)
class CostParams:
    S: int  # number of shards
    lam: float  # request rate, requests/day
    h: float  # exposure cost per request per day
    c_a: float  # fixed setup cost per erasure retrain
    c_s: float  # cost per shard retrained

    def __post_init__(self) -> None:
        if isinstance(self.S, bool) or not isinstance(self.S, (int, np.integer)) or self.S < 1:
            raise ValueError(f"S must be an int >= 1, got {self.S!r}")
        if not self.lam > 0:
            raise ValueError(f"lam must be > 0, got {self.lam!r}")
        for name in ("h", "c_a", "c_s"):
            v = getattr(self, name)
            if not (v >= 0 and math.isfinite(v)):
                raise ValueError(f"{name} must be finite and >= 0, got {v!r}")


@dataclass(frozen=True)
class KStar:
    k: int  # integer minimiser of g on {1, ..., searched upper bound}
    g: float  # g(k)
    capped: bool  # True if the true optimum may lie beyond k_max (only possible when h == 0 or k_max is small)


def expected_shards_hit(k, S: int):
    """D(k): expected number of distinct shards hit by k uniform requests. Accepts scalar or array k >= 0."""
    k = np.asarray(k, dtype=float)
    if np.any(k < 0):
        raise ValueError("k must be >= 0")
    if S == 1:
        out = np.where(k > 0, 1.0, 0.0)
    else:
        out = -S * np.expm1(k * math.log1p(-1.0 / S))  # S*(1-(1-1/S)^k), stable for large k
    return float(out) if out.ndim == 0 else out


def cost_rate(k, p: CostParams):
    """g(k), long-run cost per day of the threshold-k policy. Accepts scalar or array k > 0."""
    k_arr = np.asarray(k, dtype=float)
    if np.any(k_arr <= 0):
        raise ValueError("k must be > 0")
    batch = p.c_a + p.c_s * expected_shards_hit(k_arr, p.S) + p.h * k_arr * (k_arr - 1) / (2 * p.lam)
    out = batch * p.lam / k_arr
    return float(out) if np.ndim(out) == 0 else out


def k_upper_bound(p: CostParams) -> float:
    """Every minimiser satisfies k <= 1 + 2*lam*(c_a + c_s)/h.

    Proof: g(k) >= h(k-1)/2 and g(k*) <= g(1) = lam*(c_a + c_s). Infinite when h == 0.
    """
    return math.inf if p.h == 0 else 1.0 + 2.0 * p.lam * (p.c_a + p.c_s) / p.h


def k_star_exact(p: CostParams, k_max: int = DEFAULT_K_MAX) -> KStar:
    """Exact integer minimiser by exhaustive evaluation on {1, ..., min(k_upper_bound, k_max)}.

    Assumption-free: does not rely on convexity of g (Proposition P1), so tests can use it to check P1.
    Ties resolve to the smallest k.
    """
    if k_max < 1:
        raise ValueError("k_max must be >= 1")
    ub = k_upper_bound(p)
    hi = k_max if ub > k_max else max(1, math.floor(ub))
    ks = np.arange(1, hi + 1, dtype=float)
    g = cost_rate(ks, p)
    i = int(np.argmin(g))
    return KStar(k=i + 1, g=float(g[i]), capped=ub > k_max)


def k_star_closed_form(p: CostParams) -> float | None:
    """Heuristic k* ~ sqrt(2*lam*c_a / (h - lam*c_s/S)); None when h <= lam*c_s/S (formula invalid)."""
    denom = p.h - p.lam * p.c_s / p.S
    if denom <= 0:
        return None
    return math.sqrt(2.0 * p.lam * p.c_a / denom)
