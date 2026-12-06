"""Event-time data model. Time in days.

A request has an *event time* (when the user filed it; the legal clock starts here, D3) and a
*seen time* (when the controller receives it; >= event time for late/out-of-order delivery).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Request:
    req_id: int
    t_event: float
    t_seen: float
    shard: int
    delta: float  # deadline window Δ for this request (deadline tiers allowed)

    @property
    def deadline(self) -> float:
        return self.t_event + self.delta

    def __post_init__(self) -> None:
        if self.t_seen < self.t_event:
            raise ValueError(f"request {self.req_id}: t_seen < t_event")
        if self.delta <= 0:
            raise ValueError(f"request {self.req_id}: delta must be > 0")


@dataclass(frozen=True)
class Trace:
    """One replayable input stream: erasure requests plus drift-refresh start times."""

    requests: tuple[Request, ...]
    refresh_starts: tuple[float, ...]
    horizon: float  # scoring window [0, horizon]; requests after it are cool-down traffic
    S: int
    meta: dict = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        ids = [r.req_id for r in self.requests]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate req_id in trace")
        if any(not 0 <= r.shard < self.S for r in self.requests):
            raise ValueError("request shard out of range")
