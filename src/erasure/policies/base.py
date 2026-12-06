"""Policy interface (spec section 5).

A policy receives an event kind and a read-only view of the controller state, and returns a Decision.
Policies hold parameters only: no randomness, no estimators (those live outside), no mutable state
that changes the decision beyond what the view shows.

Engine contract:
- `retrain=True` while the executor is busy is ignored; the policy is called again at RETRAIN_END.
- `wake_at` <= now is ignored; the policy is called again at the next event.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol

from erasure.stream.pending import PendingSet

# Reason codes (spec E3)
SIZE_THRESHOLD = "size-threshold"
DEADLINE_GUARD = "deadline-guard"
DRIFT_PIGGYBACK = "drift-piggyback"
PERIODIC = "periodic"
IMMEDIATE = "immediate"
EXPOSURE_BALANCE = "exposure-balance"  # P7 Greedy-D (new code; spec E3 list to be extended)
MATURITY = "maturity"  # P9 MLAP OnlTree: quasi-root (setup) became mature (new code)


class EventKind(IntEnum):
    # Order = processing priority at equal timestamps: completions free resources before decisions.
    RETRAIN_END = 0
    REFRESH_END = 1
    REFRESH_START = 2
    REQUEST = 3
    WAKEUP = 4


@dataclass(frozen=True)
class Decision:
    retrain: bool = False
    shards: frozenset[int] | None = None  # None = every shard with pending requests
    reason: str = ""
    wake_at: float | None = None


NOOP = Decision()


@dataclass
class StateView:
    """What a policy may read. Rebuilt by the engine; policies must not keep references."""

    now: float
    pending: PendingSet
    busy: bool
    rho: float
    S: int
    rho_refresh: float = 0.0
    lam_hat: float | None = None  # from stream.estimators; None if the run has no estimators
    mu_hat: float | None = None

    def guard_time(self) -> float | None:
        """Latest safe start time for the earliest-deadline pending request under D1 (capacity 1):
        an in-flight retrain may need up to rho to finish, then ours needs rho."""
        d = self.pending.earliest_deadline()
        return None if d is None else d - 2 * self.rho


class Policy(Protocol):
    name: str

    def decide(self, kind: EventKind, view: StateView) -> Decision: ...
