"""Offline benchmark P* (D11): hindsight optimum as a MILP, and its LP relaxation as a lower bound.

Model (all requests, refresh times known in advance; executor capacity NOT enforced):
- An erasure retrain may start at any request's seen time t; it rebuilds a chosen set of shards at cost
  c_a + c_s * |shards| and erases the chosen requests at t + rho.
  Without the capacity constraint, starting at the latest seen time among a batch's members is optimal
  (starting earlier is infeasible, later only adds exposure), so candidate start times = seen times. Exact.
- A refresh starting at R erases, for free, any request seen by R with deadline >= R + rho_refresh (D2);
  exposure still runs until R + rho_refresh.
- Exposure cost h * (erasure time - t_event). Every request must be erased by its deadline.
Dropping the capacity constraint can only lower the optimum, so OPT_nocap <= OPT_true, and the LP
relaxation is lower still: ALG / bound is an UPPER bound on the true ratio ALG / OPT_true (safe to report).
Requests with no feasible option (late arrivals, D9) are excluded and reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from erasure.stream.events import Request, Trace


@dataclass(frozen=True)
class OfflineResult:
    value: float  # optimal objective (MILP) or lower bound (LP)
    exact: bool  # True for the MILP optimum, False for the LP relaxation
    status: str
    n_requests: int
    excluded: tuple[int, ...]  # req_ids with no feasible option
    n_vars: int


def _options(trace: Trace, rho: float, rho_refresh: float):
    """Per request: list of (kind, key, exposure_end) options. key = start time index or refresh index."""
    times = np.array(sorted({r.t_seen for r in trace.requests}))
    refresh = np.array(sorted(trace.refresh_starts))
    opts: dict[int, list[tuple[str, int, float]]] = {}
    excluded = []
    for r in trace.requests:
        o: list[tuple[str, int, float]] = []
        lo = np.searchsorted(times, r.t_seen - 1e-12)
        hi = np.searchsorted(times, r.deadline - rho + 1e-12, side="right")
        o += [("e", int(i), float(times[i] + rho)) for i in range(lo, hi)]
        lo = np.searchsorted(refresh, r.t_seen - 1e-12)
        hi = np.searchsorted(refresh, r.deadline - rho_refresh + 1e-12, side="right")
        o += [("f", int(i), float(refresh[i] + rho_refresh)) for i in range(lo, hi)]
        if o:
            opts[r.req_id] = o
        else:
            excluded.append(r.req_id)
    return times, opts, tuple(excluded)


def offline_optimum(trace: Trace, rho: float, rho_refresh: float, c_a: float, c_s: float, h: float,
                    relax: bool = False, time_limit: float | None = None) -> OfflineResult:
    times, opts, excluded = _options(trace, rho, rho_refresh)
    reqs = {r.req_id: r for r in trace.requests if r.req_id in opts}

    # variables: y_t (start at time t), z_(t,s) (shard s rebuilt at t), x_(r,option)
    used_t = sorted({k for o in opts.values() for kind, k, _ in o if kind == "e"})
    y_idx = {t: i for i, t in enumerate(used_t)}
    z_keys = sorted({(k, reqs[rid].shard) for rid, o in opts.items() for kind, k, _ in o if kind == "e"})
    z_idx = {key: len(y_idx) + i for i, key in enumerate(z_keys)}
    nv = len(y_idx) + len(z_idx)
    x_list: list[tuple[int, str, int, float]] = []
    for rid, o in opts.items():
        for kind, k, end in o:
            x_list.append((rid, kind, k, end))
    x0 = nv
    nv += len(x_list)

    cost = np.zeros(nv)
    cost[: len(y_idx)] = c_a
    cost[len(y_idx): len(y_idx) + len(z_idx)] = c_s
    for j, (rid, _, _, end) in enumerate(x_list):
        cost[x0 + j] = h * (end - reqs[rid].t_event)

    rows, cols, vals, lb, ub = [], [], [], [], []
    row = 0
    # each request erased exactly once
    by_req: dict[int, list[int]] = {}
    for j, (rid, *_rest) in enumerate(x_list):
        by_req.setdefault(rid, []).append(x0 + j)
    for rid, js in by_req.items():
        rows += [row] * len(js); cols += js; vals += [1.0] * len(js); lb.append(1.0); ub.append(1.0); row += 1
    # x_(r,t) <= z_(t, shard(r))
    for j, (rid, kind, k, _) in enumerate(x_list):
        if kind == "e":
            rows += [row, row]; cols += [x0 + j, z_idx[(k, reqs[rid].shard)]]; vals += [1.0, -1.0]
            lb.append(-np.inf); ub.append(0.0); row += 1
    # z_(t,s) <= y_t
    for (k, s), zi in z_idx.items():
        rows += [row, row]; cols += [zi, y_idx[k]]; vals += [1.0, -1.0]; lb.append(-np.inf); ub.append(0.0); row += 1

    A = coo_matrix((vals, (rows, cols)), shape=(row, nv)).tocsr()
    integrality = np.zeros(nv)
    if not relax:
        integrality[: len(y_idx) + len(z_idx)] = 1  # x stays continuous: integral at optimum given y, z
    options = {"disp": False}
    if time_limit is not None:
        options["time_limit"] = time_limit
    res = milp(cost, constraints=LinearConstraint(A, lb, ub), integrality=integrality,
               bounds=Bounds(np.zeros(nv), np.ones(nv)), options=options)
    if res.status not in (0,) or res.x is None:
        return OfflineResult(math.nan, not relax, res.message, len(reqs), excluded, nv)
    return OfflineResult(float(res.fun), not relax, "optimal", len(reqs), excluded, nv)


def brute_force_optimum(trace: Trace, rho: float, rho_refresh: float, c_a: float, c_s: float, h: float) -> float:
    """Exhaustive search over every request's option (tiny traces only): exact OPT_nocap by definition."""
    import itertools

    times, opts, excluded = _options(trace, rho, rho_refresh)
    if excluded:
        raise ValueError("brute force expects every request to have an option")
    reqs = {r.req_id: r for r in trace.requests}
    ids = sorted(opts)
    best = math.inf
    for choice in itertools.product(*[opts[i] for i in ids]):
        starts = {k for kind, k, _ in choice if kind == "e"}
        shard_sets = {(k, reqs[i].shard) for i, (kind, k, _) in zip(ids, choice) if kind == "e"}
        exposure = sum(end - reqs[i].t_event for i, (_, _, end) in zip(ids, choice))
        best = min(best, c_a * len(starts) + c_s * len(shard_sets) + h * exposure)
    return best


def online_full_cost(res, h: float, exclude=()) -> float:
    """Total cost of an online run over ALL requests and ALL erasure retrains (no scoring window), to compare
    with P*. Requests in `exclude` (P*'s infeasible late arrivals) contribute no exposure. Infinite if any other
    request is unresolved or misses its deadline (an infeasible schedule has no finite ratio)."""
    exclude = set(exclude)
    total = sum(b.cost for b in res.retrains if b.kind == "erasure")
    for r in res.trace.requests:
        if r.req_id in exclude:
            continue
        o = res.outcomes.get(r.req_id)
        if o is None or math.isnan(o.erased_at) or o.erased_at > r.deadline + 1e-9:
            return math.inf
        total += h * (o.erased_at - r.t_event)
    return total
