"""Proposed policies P5, P6 and comparison policies P7 and the fixed-k component of P8 (spec section 5).

All use the D1 deadline guard: retrain no later than earliest pending deadline - 2*rho.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

from erasure.policies.base import (
    DEADLINE_GUARD,
    EXPOSURE_BALANCE,
    NOOP,
    SIZE_THRESHOLD,
    Decision,
    EventKind,
    StateView,
)
from erasure.theory.cost_model import CostParams, k_star_exact
from erasure.theory.renewal import renewal_k_star


def _round_sig(x: float, sig: int = 4) -> float:
    return 0.0 if x == 0 else round(x, sig - 1 - int(math.floor(math.log10(abs(x)))))


@lru_cache(maxsize=4096)
def _k_star_cached(S: int, lam: float, h: float, c_a: float, c_s: float, k_max: int) -> int:
    return k_star_exact(CostParams(S=S, lam=lam, h=h, c_a=c_a, c_s=c_s), k_max=k_max).k


@lru_cache(maxsize=65536)
def _renewal_k_cached(S: int, lam: float, mu: float, T: float, h: float, c_a: float, c_s: float, k_max: int) -> int:
    return renewal_k_star(T, mu, CostParams(S=S, lam=lam, h=h, c_a=c_a, c_s=c_s), k_max=k_max)


def k_star_for(view: StateView, h: float, c_a: float, c_s: float, k_max: int, rule: str = "renewal") -> int:
    """k* at the current estimates (rounded to 3 significant digits for caching).

    rule="renewal" (D10): argmin of the renewal-reward cost with deadline cap T = Δ - 2ρ (Δ of the oldest
    pending request, which opened the cycle) and refresh rate μ̂.
    rule="static": argmin of g(k) (no cap, no refreshes) — the original spec rule, kept for ablation.
    """
    if view.lam_hat is None:
        raise ValueError("this policy needs rate estimators (simulate(..., estimators=...))")
    lam = max(_round_sig(view.lam_hat, 3), 1e-9)
    if rule == "static":
        return _k_star_cached(view.S, lam, h, c_a, c_s, k_max)
    if rule != "renewal":
        raise ValueError(f"unknown k rule {rule!r}")
    oldest = view.pending.oldest()
    T = max(0.0, (oldest.delta if oldest is not None else math.inf) - 2 * view.rho)
    mu = _round_sig(view.mu_hat or 0.0, 3)
    return _renewal_k_cached(view.S, lam, mu, _round_sig(T, 4), h, c_a, c_s, k_max)


def _exposure_trigger(view: StateView, h: float, c_a: float, c_s: float) -> tuple[bool, float]:
    """Greedy-D balance: (accrued exposure >= service cost now?, time when it will be)."""
    n = len(view.pending)
    service = c_a + c_s * len(view.pending.shards())
    if h <= 0 or n == 0:
        return False, math.inf
    accrued = h * (n * view.now - view.pending.sum_t_event())
    return accrued >= service - 1e-9, (service / h + view.pending.sum_t_event()) / n


def _count_or_exposure(view: StateView, k: int, trigger: str, h: float, c_a: float, c_s: float) -> Decision | None:
    """D13: fire on k pending, or (hybrid) on exposure balance, whichever first; else wake at the balance time."""
    if trigger not in ("hybrid", "count"):
        raise ValueError(f"unknown trigger {trigger!r}")
    if len(view.pending) >= k:
        return Decision(retrain=True, reason=SIZE_THRESHOLD)
    if trigger == "hybrid":
        now_due, t_balance = _exposure_trigger(view, h, c_a, c_s)
        if now_due:
            return Decision(retrain=True, reason=EXPOSURE_BALANCE)
        if math.isfinite(t_balance):
            g = view.guard_time()
            return Decision(wake_at=min(t_balance, g) if g is not None else t_balance)
    return None


def _guarded(view: StateView, trigger: Decision | None) -> Decision:
    """Apply the deadline guard; otherwise return `trigger` (or wait until the guard time)."""
    g = view.guard_time()
    if g is None:
        return NOOP
    if view.now >= g - 1e-12:
        return Decision(retrain=True, reason=DEADLINE_GUARD)
    if trigger is not None:
        return trigger if trigger.wake_at is not None else Decision(trigger.retrain, trigger.shards, trigger.reason, g)
    return Decision(wake_at=g)


@dataclass(frozen=True)
class FixedKGuard:
    """Size threshold k with the deadline guard (P2 + guard). P8 picks the best k per trace in hindsight."""

    k: int
    name: str = ""

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError("k must be >= 1")
        if not self.name:
            object.__setattr__(self, "name", f"fixed-k{self.k}+guard")

    def decide(self, kind: EventKind, view: StateView) -> Decision:
        trig = Decision(retrain=True, reason=SIZE_THRESHOLD) if len(view.pending) >= self.k else None
        return _guarded(view, trig)


@dataclass(frozen=True)
class ProposedA:
    """P5: retrain when pending >= k*(λ̂, μ̂, Δ) (D10) or, with trigger="hybrid" (D13, default), when accrued
    exposure reaches the service cost — whichever first — or when the deadline guard fires."""

    h: float
    c_a: float
    c_s: float
    k_rule: str = "renewal"
    trigger: str = "hybrid"
    k_max: int = 100_000
    name: str = "P5-proposed-A"

    def decide(self, kind: EventKind, view: StateView) -> Decision:
        if len(view.pending) == 0:
            return NOOP
        k = k_star_for(view, self.h, self.c_a, self.c_s, self.k_max, self.k_rule)
        return _guarded(view, _count_or_exposure(view, k, self.trigger, self.h, self.c_a, self.c_s))


@dataclass(frozen=True)
class ProposedB:
    """P6: P5 plus the drift hold rule.

    At a size trigger, hold if a refresh is likely to arrive in time to take the earliest-deadline request:
        P(refresh within s) = 1 - exp(-μ̂ s) >= theta,  s = (earliest deadline - rho_refresh) - now
    i.e. the latest refresh start that still finishes before that deadline (D2). The guard always wins.
    """

    h: float
    c_a: float
    c_s: float
    theta: float = 0.9
    k_rule: str = "renewal"
    trigger: str = "hybrid"
    k_max: int = 100_000
    name: str = "P6-proposed-B"

    def __post_init__(self) -> None:
        if not 0 < self.theta <= 1:
            raise ValueError("theta must be in (0, 1]")

    def hold_probability(self, view: StateView) -> float:
        d = view.pending.earliest_deadline()
        if d is None or not view.mu_hat:
            return 0.0
        s = d - view.rho_refresh - view.now
        return 0.0 if s <= 0 else 1.0 - math.exp(-view.mu_hat * s)

    def decide(self, kind: EventKind, view: StateView) -> Decision:
        if len(view.pending) == 0:
            return NOOP
        k = k_star_for(view, self.h, self.c_a, self.c_s, self.k_max, self.k_rule)
        trig = _count_or_exposure(view, k, self.trigger, self.h, self.c_a, self.c_s)
        if trig is None or not trig.retrain:
            return _guarded(view, trig)
        if self.hold_probability(view) < self.theta:
            return _guarded(view, trig)
        # Holding: the hold expires when s drops to -ln(1 - theta)/mu_hat; re-check then (or at the guard).
        release = view.pending.earliest_deadline() - view.rho_refresh + math.log1p(-self.theta) / view.mu_hat
        g = view.guard_time()
        return _guarded(view, Decision(wake_at=min(release, g)))


@dataclass(frozen=True)
class GreedyD:
    """P7: retrain when exposure cost accrued by the pending set reaches the service cost
    (h * Σ(now - t_event) >= c_a + c_s * |pending shards|), or the guard fires. Classical online-delay rule
    (TCP acknowledgement greedy; Dooly-Goldman-Scott) extended with shard-coverage service cost."""

    h: float
    c_a: float
    c_s: float
    name: str = "P7-greedy-D"

    def decide(self, kind: EventKind, view: StateView) -> Decision:
        n = len(view.pending)
        if n == 0:
            return NOOP
        service = self.c_a + self.c_s * len(view.pending.shards())
        if self.h <= 0:
            return _guarded(view, None)
        accrued = self.h * (n * view.now - view.pending.sum_t_event())
        if accrued >= service - 1e-9:
            return _guarded(view, Decision(retrain=True, reason=EXPOSURE_BALANCE))
        t_balance = (service / self.h + view.pending.sum_t_event()) / n  # accrued(t) = service
        g = view.guard_time()
        return _guarded(view, Decision(wake_at=min(t_balance, g) if g is not None else t_balance))
