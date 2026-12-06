"""Baseline policies P0-P4 (spec section 5). None of them uses estimators."""

from __future__ import annotations

import math
from dataclasses import dataclass

from erasure.policies.base import (
    DEADLINE_GUARD,
    IMMEDIATE,
    NOOP,
    PERIODIC,
    SIZE_THRESHOLD,
    Decision,
    EventKind,
    StateView,
)


@dataclass(frozen=True)
class Immediate:
    """P0: retrain the shard of the oldest pending request as soon as the executor is free (D9)."""

    name: str = "P0-immediate"

    def decide(self, kind: EventKind, view: StateView) -> Decision:
        r = view.pending.oldest()
        if r is None:
            return NOOP
        return Decision(retrain=True, shards=frozenset({r.shard}), reason=IMMEDIATE)


@dataclass(frozen=True)
class Periodic:
    """P1: retrain all pending shards at every multiple of T (phase `offset`)."""

    T: float
    offset: float = 0.0
    name: str = "P1-periodic"

    def __post_init__(self) -> None:
        if not self.T > 0:
            raise ValueError("T must be > 0")

    def _next_tick(self, now: float) -> float:
        n = math.floor((now - self.offset) / self.T + 1e-12) + 1
        return self.offset + n * self.T

    def decide(self, kind: EventKind, view: StateView) -> Decision:
        wake = self._next_tick(view.now)
        # This policy only ever schedules tick wake-ups, so every WAKEUP is a tick.
        if kind == EventKind.WAKEUP and len(view.pending) > 0:
            return Decision(retrain=True, reason=PERIODIC, wake_at=wake)
        return Decision(wake_at=wake)


@dataclass(frozen=True)
class SizeThreshold:
    """P2: retrain all pending shards once at least k requests are pending."""

    k: int
    name: str = "P2-size-threshold"

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError("k must be >= 1")

    def decide(self, kind: EventKind, view: StateView) -> Decision:
        if len(view.pending) >= self.k:
            return Decision(retrain=True, reason=SIZE_THRESHOLD)
        return NOOP


@dataclass(frozen=True)
class LazyDeadline:
    """P3: wait until the earliest pending deadline minus 2*rho (D1 guard), then retrain all pending."""

    name: str = "P3-lazy-deadline"

    def decide(self, kind: EventKind, view: StateView) -> Decision:
        g = view.guard_time()
        if g is None:
            return NOOP
        if view.now >= g - 1e-12:
            return Decision(retrain=True, reason=DEADLINE_GUARD)
        return Decision(wake_at=g)


@dataclass(frozen=True)
class PiggybackOnly:
    """P4: never run an erasure retrain; rely on drift refreshes only (shows violations without a guard)."""

    name: str = "P4-piggyback-only"

    def decide(self, kind: EventKind, view: StateView) -> Decision:
        return NOOP
