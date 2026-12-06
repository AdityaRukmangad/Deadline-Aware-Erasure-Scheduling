"""Logic behind the Streamlit demo (kept here so it is testable without a browser)."""

from __future__ import annotations

import dataclasses

import numpy as np

from erasure.experiments.grid import cell_params
from erasure.experiments.run_grid import run_policy
from erasure.experiments.sim_config import parse_sim_spec
from erasure.ledger.report import build_report, to_markdown
from erasure.metrics.core import compute_metrics
from erasure.stream.engine import simulate
from erasure.traces.generators import generate_trace

DEMO_POLICIES = ["P0", "P2", "P3", "P5", "P7", "P9"]
KEY_METRICS = ["cost_rate", "M1_compute", "M4_exposure_integral", "M3_sla_violation_rate", "M2_latency_max",
               "M5_erasure_retrains", "M6_piggyback_rate"]


def make_spec(lam_delta: float, delta: float, arrival: str, refresh_per_delta: float, c_a: float, h: float,
              S: int, tiers: str = "single", policies: list[str] | None = None):
    pols = [{"id": p} if p != "P2" else {"id": "P2", "k": 10} for p in (policies or DEMO_POLICIES)]
    cell = {"lam_delta": lam_delta, "delta": delta, "arrival": arrival, "refresh_per_delta": refresh_per_delta,
            "c_a": c_a, "h": h, "S": S, "tiers": tiers, "target_requests": 1500}
    return parse_sim_spec(cell_params(cell, False, pols, None))


def run_demo(spec, seed: int) -> dict:
    """Run every policy on one trace. Returns metrics table rows, results and the trace."""
    trace = generate_trace(spec.trace_config(), seed)
    rows, results = [], {}
    for pol in spec.build_policies():
        res = simulate(trace, pol, spec.engine_params(), estimators=spec.make_estimators())
        m = compute_metrics(res, spec.h)
        results[pol.name] = (res, m)
        rows.append({"policy": pol.name, **{k: m[k] for k in KEY_METRICS}})
    return {"rows": rows, "results": results, "trace": trace}


def pending_timeline(res, grid_points: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Number of pending (seen, not yet erased) requests over time."""
    t_end = res.trace.horizon
    ts = np.linspace(0, t_end, grid_points)
    seen = np.array([o.request.t_seen for o in res.outcomes.values()])
    erased = np.array([o.erased_at if not np.isnan(o.erased_at) else np.inf for o in res.outcomes.values()])
    return ts, np.array([int(np.sum((seen <= t) & (erased > t))) for t in ts])


def report_markdown(res, m, h: float) -> str:
    """Report with its title demoted so it nests inside the demo page."""
    md = to_markdown(build_report(res, m, h))
    return md.replace("# Erasure compliance report", "#### Erasure compliance report", 1).replace("\n## Limits", "\n##### Limits")


def tamper(res, index: int):
    """Return a copy of the ledger with one entry's detail altered (for the tamper demo)."""
    import copy

    led = copy.deepcopy(res.ledger)
    i = min(max(index, 0), len(led) - 1)
    led._entries[i] = dataclasses.replace(led._entries[i], detail=led._entries[i].detail + ";tampered")
    return led
