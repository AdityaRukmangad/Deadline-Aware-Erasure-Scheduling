"""Metrics M1-M6 (spec section 8) computed from a RunResult.

Conventions:
- Latency and exposure run from event time to erasure time (legal clock, D3).
- Unresolved requests (not erased by run_until) are SLA violations; their exposure is censored at run_until.
- Late arrivals (D9) are excluded from the policy violation rate M3 and reported separately.
- M1 counts erasure retrains only; refresh cost is sunk and reported separately (D7).
- Scoring window: requests with t_event <= horizon and retrains starting <= horizon. Later traffic is
  cool-down (keeps the end of the run from starving batches) and is not scored.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from erasure.policies.base import DEADLINE_GUARD, EXPOSURE_BALANCE, IMMEDIATE, MATURITY, PERIODIC, SIZE_THRESHOLD
from erasure.stream.engine import RunResult

ERASURE_REASONS = (DEADLINE_GUARD, EXPOSURE_BALANCE, IMMEDIATE, MATURITY, PERIODIC, SIZE_THRESHOLD)


def compute_metrics(res: RunResult, h: float) -> dict[str, float]:
    p = res.params
    H = res.trace.horizon
    scored = [r for r in res.trace.requests if r.t_event <= H]
    n = len(scored)
    erased_at = np.full(n, math.nan)
    late = np.zeros(n, dtype=bool)
    via_refresh = np.zeros(n, dtype=bool)
    t_event = np.empty(n)
    deadline = np.empty(n)
    for i, r in enumerate(scored):
        t_event[i], deadline[i] = r.t_event, r.deadline
        o = res.outcomes.get(r.req_id)
        if o is None:  # never seen before run_until
            late[i] = r.t_seen + p.rho > r.deadline
            continue
        late[i] = o.late_arrival
        erased_at[i] = o.erased_at
        via_refresh[i] = o.via == "refresh"

    resolved = ~np.isnan(erased_at)
    latency = erased_at - t_event
    exposure = np.where(resolved, latency, p.run_until - t_event)
    violated = ~resolved | (erased_at > deadline + 1e-9)
    on_time_policy = ~late

    erasure = [b for b in res.retrains if b.kind == "erasure" and b.start <= H]
    refresh = [b for b in res.retrains if b.kind == "refresh" and b.start <= H]
    reasons = Counter(b.reason for b in erasure)
    m1 = float(sum(b.cost for b in erasure))
    m4 = float(exposure.sum())
    lat = latency[resolved]

    out = {
        "n_requests": float(n),
        "M1_compute": m1,
        "M2_latency_mean": float(lat.mean()) if lat.size else math.nan,
        "M2_latency_p95": float(np.percentile(lat, 95)) if lat.size else math.nan,
        "M2_latency_max": float(lat.max()) if lat.size else math.nan,
        "M3_sla_violation_rate": float(violated[on_time_policy].mean()) if on_time_policy.any() else 0.0,
        "M3_late_arrival_rate": float(late.mean()) if n else 0.0,
        "M3_late_arrival_violations": float((violated & late).sum()),
        "M4_exposure_integral": m4,
        "M5_erasure_retrains": float(len(erasure)),
        "M6_piggyback_rate": float(via_refresh.mean()) if n else 0.0,
        "unresolved": float((~resolved).sum()),
        "refresh_events": float(len(refresh)),
        "refresh_cost_sunk": float(sum(b.cost for b in refresh)),
        "total_cost": m1 + h * m4,  # objective: compute + h * exposure
        "cost_rate": (m1 + h * m4) / H,  # per day, comparable with theory g(k)
        "ledger_completeness": res.ledger.completeness(r.req_id for r in scored),
    }
    if not math.isnan(res.decide_seconds) and res.n_decisions:
        # M11: wall time per policy decision. Measured, not simulated, so only present when profiled and
        # excluded from determinism checks. Fraction of retrain time needs real rho (Phase 3).
        out["M11_us_per_decision"] = 1e6 * res.decide_seconds / res.n_decisions
    for reason in sorted(set(ERASURE_REASONS) | set(reasons)):
        out[f"M5_retrains_{reason}"] = float(reasons.get(reason, 0))
    return out
