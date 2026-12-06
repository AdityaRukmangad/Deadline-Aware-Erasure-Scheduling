"""Discrete-event controller loop in virtual time (simulation mode).

The controller is a stateful operator over a stream ordered by *seen* time; deadlines are on
*event* time (D3). Rules implemented here:
- D1: one erasure-retrain executor; duration rho (D8); requests arriving during a retrain wait.
- D2/D7: a refresh snapshots the pending requests it can finish on time (deadline >= start + rho_refresh),
  runs on its own pipeline for rho_refresh, and erases them at its end. Requests it would finish late stay
  pending under the policy's deadline guard. In-flight erasure retrains are unaffected.
- D9: a request is a late arrival if t_seen + rho > deadline.
The same function replays any Trace, so a trace written to a log and read back gives identical results.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

from erasure.ledger.ledger import Ledger
from erasure.policies.base import DRIFT_PIGGYBACK, EventKind, Policy, StateView
from erasure.stream.estimators import Estimators
from erasure.stream.events import Request, Trace
from erasure.stream.pending import PendingSet


@dataclass(frozen=True)
class EngineParams:
    rho: float  # erasure retrain duration (days)
    rho_refresh: float  # drift-refresh duration (days)
    c_a: float  # setup cost per retrain
    c_s: float  # cost per shard rebuilt
    run_until: float  # stop processing events after this time; still-pending requests are unresolved

    def __post_init__(self) -> None:
        if self.rho < 0 or self.rho_refresh < 0:
            raise ValueError("durations must be >= 0")
        if self.c_a < 0 or self.c_s < 0:
            raise ValueError("costs must be >= 0")


@dataclass(frozen=True)
class RetrainRecord:
    kind: str  # "erasure" or "refresh"
    start: float
    end: float
    shards: tuple[int, ...]
    req_ids: tuple[int, ...]
    cost: float
    reason: str


@dataclass
class Outcome:
    request: Request
    late_arrival: bool
    erased_at: float = math.nan  # nan = unresolved by run_until
    via: str | None = None  # "erasure" or "refresh"
    batch_id: int | None = None


@dataclass
class RunResult:
    policy: str
    trace: Trace
    params: EngineParams
    outcomes: dict[int, Outcome]
    retrains: list[RetrainRecord] = field(default_factory=list)  # erasure + refresh, in start order
    ledger: Ledger = field(default_factory=Ledger)
    n_decisions: int = 0
    decide_seconds: float = math.nan  # total wall time inside policy.decide (M11); nan unless profiled
    decide_latencies: list = field(default_factory=list)  # per-decision seconds (M11); empty unless profiled


def simulate(trace: Trace, policy: Policy, params: EngineParams, estimators: Estimators | None = None,
             profile: bool = False) -> RunResult:
    rho = params.rho
    heap: list[tuple[float, int, int, object]] = []
    seq = 0

    def push(t: float, kind: EventKind, payload: object = None) -> None:
        nonlocal seq
        heapq.heappush(heap, (t, int(kind), seq, payload))
        seq += 1

    for r in trace.requests:
        push(r.t_seen, EventKind.REQUEST, r)
    for t in trace.refresh_starts:
        push(t, EventKind.REFRESH_START)

    pending = PendingSet()
    outcomes: dict[int, Outcome] = {}
    result = RunResult(policy=policy.name, trace=trace, params=params, outcomes=outcomes)
    ledger = result.ledger
    view = StateView(now=0.0, pending=pending, busy=False, rho=rho, S=trace.S, rho_refresh=params.rho_refresh)
    decide_time = 0.0
    wakeups: set[float] = set()

    def start_batch(kind: str, now: float, duration: float, reqs: list[Request], shards, reason: str) -> int:
        cost = params.c_a + params.c_s * len(shards)
        bid = len(result.retrains)
        result.retrains.append(
            RetrainRecord(kind, now, now + duration, tuple(sorted(shards)), tuple(r.req_id for r in reqs), cost, reason)
        )
        for r in reqs:
            outcomes[r.req_id].batch_id = bid
            ledger.append(now, r.req_id, "scheduled", f"batch={bid};reason={reason}")
        push(now + duration, EventKind.RETRAIN_END if kind == "erasure" else EventKind.REFRESH_END, bid)
        return bid

    def finish_batch(now: float, bid: int) -> None:
        rec = result.retrains[bid]
        for rid in rec.req_ids:
            o = outcomes[rid]
            o.erased_at, o.via = now, rec.kind
            ledger.append(now, rid, "erased", f"batch={bid};via={rec.kind}")

    while heap:
        t, k, _, payload = heapq.heappop(heap)
        if t > params.run_until:
            break
        kind = EventKind(k)
        view.now = t

        if kind == EventKind.REQUEST:
            r: Request = payload  # type: ignore[assignment]
            outcomes[r.req_id] = Outcome(request=r, late_arrival=r.t_seen + rho > r.deadline)
            ledger.append(r.t_event, r.req_id, "received", f"shard={r.shard};deadline={r.deadline:.6f}")
            ledger.append(t, r.req_id, "seen", "")
            pending.add(r)
            if estimators is not None:
                estimators.on_request(t)
        elif kind == EventKind.REFRESH_START:
            if estimators is not None:
                estimators.on_refresh(t)
            end = t + params.rho_refresh
            snap = pending.pop_where(lambda r: r.deadline >= end)
            start_batch("refresh", t, params.rho_refresh, snap, range(trace.S), DRIFT_PIGGYBACK)
        elif kind == EventKind.REFRESH_END:
            finish_batch(t, payload)  # type: ignore[arg-type]
        elif kind == EventKind.RETRAIN_END:
            finish_batch(t, payload)  # type: ignore[arg-type]
            view.busy = False
        elif kind == EventKind.WAKEUP:
            wakeups.discard(t)

        if estimators is not None:
            view.lam_hat, view.mu_hat = estimators.lam.rate(t), estimators.mu.rate(t)
        if profile:
            t0 = time.perf_counter()
            d = policy.decide(kind, view)
            dt = time.perf_counter() - t0
            decide_time += dt
            result.decide_latencies.append(dt)
        else:
            d = policy.decide(kind, view)
        result.n_decisions += 1
        if d.retrain and not view.busy and len(pending) > 0:
            shards = pending.shards() if d.shards is None else (d.shards & pending.shards())
            reqs = pending.pop_shards(shards)
            if reqs:
                start_batch("erasure", t, rho, reqs, shards, d.reason)
                view.busy = True
        if d.wake_at is not None and d.wake_at > t and d.wake_at not in wakeups:
            wakeups.add(d.wake_at)
            push(d.wake_at, EventKind.WAKEUP)

    if profile:
        result.decide_seconds = decide_time
    for o in outcomes.values():
        if math.isnan(o.erased_at):
            ledger.append(params.run_until, o.request.req_id, "unresolved", "")
    return result
