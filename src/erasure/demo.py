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


# ---------------------------------------------------------------- MVP additions: replay, downloads, archived results

import json  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

from erasure.experiments.sim_config import COST_AWARE, POLICIES  # noqa: E402
from erasure.ledger.report import build_report as _build_report  # noqa: E402
from erasure.stream.engine import EngineParams  # noqa: E402
from erasure.stream.estimators import EstimatorConfig, Estimators  # noqa: E402
from erasure.stream.replay import read_trace, write_trace  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SAMPLE_LOG = REPO / "app" / "sample_trace.jsonl"


def trace_from_bytes(data: bytes):
    """Parse an uploaded JSONL replay log (format of erasure.stream.replay)."""
    with tempfile.NamedTemporaryFile("wb", suffix=".jsonl", delete=False) as fh:
        fh.write(data)
        path = fh.name
    try:
        return read_trace(path)
    finally:
        Path(path).unlink(missing_ok=True)


def run_on_trace(trace, policies: list[str], c_a: float, c_s: float, h: float, rho: float, rho_refresh: float) -> dict:
    """Run the chosen policies on a given (e.g. replayed) trace."""
    if not trace.requests:
        raise ValueError("the log has no requests")
    max_delta = max(r.delta for r in trace.requests)
    params = EngineParams(rho, rho_refresh, c_a, c_s, run_until=trace.horizon + max_delta + 2 * rho + rho_refresh)
    lam = len([r for r in trace.requests if r.t_event <= trace.horizon]) / trace.horizon
    rows, results = [], {}
    for pid in policies:
        kw = {"h": h, "c_a": c_a, "c_s": c_s} if pid in COST_AWARE else ({"k": 10} if pid == "P2" else {})
        pol = POLICIES[pid](**kw)
        res = simulate(trace, pol, params, estimators=Estimators(EstimatorConfig(), nominal_lam=lam))
        m = compute_metrics(res, h)
        results[pol.name] = (res, m)
        rows.append({"policy": pol.name, **{k: m[k] for k in KEY_METRICS}})
    return {"rows": rows, "results": results, "trace": trace}


def make_sample_log(path: Path = SAMPLE_LOG, seed: int = 7) -> Path:
    """Write a small bursty sample log (used by the demo and its test)."""
    spec = make_spec(50, 7.0, "mmpp5", 0.3, 5.0, 0.5, 20, "two", ["P5"])
    tr = generate_trace(spec.trace_config(), seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_trace(tr, path)
    return path


def ledger_jsonl(res) -> str:
    return "\n".join(json.dumps({k: getattr(e, k) for k in ("seq", "t", "req_id", "kind", "detail", "prev_hash", "hash")})
                     for e in res.ledger.entries()) + "\n"


def report_json(res, m, h: float) -> str:
    return json.dumps(_build_report(res, m, h), indent=2, default=str)


def load_hypotheses(path: Path = REPO / "paper" / "tables" / "hypotheses.json") -> list[dict]:
    """Key results of the simulation study as display rows (from the analysis output)."""
    if not path.exists():
        return []
    h = json.loads(path.read_text(encoding="utf-8"))
    c = h["core"]
    rows = [
        ("Deadline violations, guarded policies", "0", f"{c['O2_max_violation_guarded']:.0f}"),
        ("P5 compute ≥30% below retrain-on-request (cells)", "all", f"{c['H1']['cells_pass']}/{c['H1']['cells']}"),
        ("P5 vs best tuned periodic/threshold (median)", "≤ −15%", f"{100 * c['O3_vs_best_tuned_P1P2']['median_rel']:+.1f}%"),
        ("P5 vs best fixed k in hindsight (median)", "–", f"{100 * c['vs_P8_oracle']['median_rel']:+.1f}%"),
        ("P5 vs Greedy-D / MLAP (median)", "–", f"{100 * c['vs_P7']['median_rel']:+.1f}% / {100 * c['vs_P9']['median_rel']:+.1f}%"),
        ("Mean ratio to offline optimum", "≤ 1.2", f"{c['H4_O5_M7_P5']['mean']:.2f}"),
    ]
    if "tiers" in h:
        rows.append(("Two deadline tiers: P5 vs best tuned (median)", "–", f"{100 * h['tiers']['two']['median_vs_best_tuned']:+.1f}%"))
    if "M12_O7" in h:
        rows.append(("Worst cost change under ±50% rate error", "≤ 10%", f"{100 * h['M12_O7']['worst_abs']:.1f}%"))
    return [{"result": a, "target": b, "measured": v} for a, b, v in rows]


def load_real_summary(path: Path = REPO / "results_archive" / "real" / "summary.json") -> list[dict]:
    """Real-training validation as display rows."""
    if not path.exists():
        return []
    out = []
    for r in json.loads(path.read_text(encoding="utf-8")):
        cal = r.get("calibration_cpu") or {}
        p5 = next((v for p, v in r["cpu_saving_vs_P0"].items() if p.startswith("P5")), float("nan"))
        out.append({"dataset": r["dataset"], "learner": r["learner"].upper(), "seeds": r["seeds"],
                    "refreshes/seed": round(r["refreshes_per_seed"], 1),
                    "c_a/c_s": round(cal["c_a"] / cal["c_s"], 1) if cal else None,
                    "cost-model error (max)": f"{100 * max(abs(v) for v in r['m10_out_of_sample'].values()):.1f}%" if r["m10_out_of_sample"] else "–",
                    "P5 CPU vs P0": f"{100 * -p5:+.0f}%", "erasure failures (M9)": int(r["M9_failures_total"]),
                    "ledger verified": bool(r["E2_all_chains_ok"]), "accuracy spread (pp)": round(r["accuracy_spread_pp"], 3)})
    return out
