"""Compliance report per run (spec E1–E4): SLA compliance, audit completeness + chain verification,
reason-coded decisions, energy. Markdown + JSON. Normative parameters are stated, not hidden.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

LIMITS = (
    "Exact unlearning here covers the deployed model only — not backups, logs, caches, derived datasets or "
    "predictions already released. The deadline Δ is a policy choice derived from, not equal to, the legal text "
    "(GDPR Art. 17 'without undue delay'; Art. 12(3) concerns informing the data subject within one month, "
    "extendable) [VERIFY wording with legal text]. The exposure weight h is normative and is reported as a "
    "sensitivity range, never as a single 'true' value."
)


def energy_block(cpu_s: float | None, n_erased: int, p0_cpu_s: float | None = None,
                 watts_per_core: float | None = None, grid_g_co2_per_kwh: float | None = None) -> dict:
    """E4 (D24): CPU-seconds per erased request and saving vs P0; kWh/CO2e only with supplied parameters."""
    out = {"cpu_s_total": cpu_s, "cpu_s_per_erased_request": (cpu_s / n_erased) if cpu_s is not None and n_erased else None}
    if cpu_s is not None and p0_cpu_s:
        out["saving_vs_P0"] = 1 - cpu_s / p0_cpu_s
    if cpu_s is not None and watts_per_core is not None:
        kwh = cpu_s * watts_per_core / 3.6e6
        out["kwh"] = kwh
        if grid_g_co2_per_kwh is not None:
            out["g_co2e"] = kwh * grid_g_co2_per_kwh
        out["assumptions"] = {"watts_per_core": watts_per_core, "grid_g_co2_per_kwh": grid_g_co2_per_kwh,
                              "note": "supplied by the operator; [VERIFY] source"}
    return out


def build_report(res, metrics: dict, h: float, energy: dict | None = None) -> dict:
    ok, bad = res.ledger.verify()
    H = res.trace.horizon
    # same scoring window as the metrics: retrains starting by the horizon (cool-down traffic excluded)
    reasons = Counter(b.reason for b in res.retrains if b.start <= H)
    H = res.trace.horizon  # same scoring window as the metrics (cool-down traffic excluded)
    erased = sum(1 for o in res.outcomes.values() if o.via and o.request.t_event <= H)
    return {
        "policy": res.policy,
        "requests": int(metrics["n_requests"]),
        "E1_sla_compliance": 1 - metrics["M3_sla_violation_rate"],
        "late_arrivals": metrics["M3_late_arrival_rate"],
        "latency_days": {"mean": metrics["M2_latency_mean"], "p95": metrics["M2_latency_p95"], "max": metrics["M2_latency_max"]},
        "E2_audit": {"chain_verified": ok, "first_bad_entry": bad, "head_hash": res.ledger.head,
                     "entries": len(res.ledger), "completeness": metrics["ledger_completeness"]},
        "E3_reason_codes": dict(sorted(reasons.items())),
        "E4_energy": energy or {},
        "erasure_retrains": int(metrics["M5_erasure_retrains"]),
        "piggyback_rate": metrics["M6_piggyback_rate"],
        "compute_cost": metrics["M1_compute"],
        "exposure_request_days": metrics["M4_exposure_integral"],
        "h_used": h,
        "erased_requests": erased,
        "limits": LIMITS,
    }


def _chain(a: dict) -> str:
    return "VERIFIED" if a["chain_verified"] else f"BROKEN at entry {a['first_bad_entry']}"


def to_markdown(rep: dict) -> str:
    a = rep["E2_audit"]
    lines = [f"# Erasure compliance report — {rep['policy']}", "",
             f"- Requests: {rep['requests']} · erased: {rep['erased_requests']} · late arrivals (infeasible on receipt): {rep['late_arrivals']:.3%}",
             f"- **E1 SLA compliance: {rep['E1_sla_compliance']:.4%}**",
             f"- Erasure latency (days): mean {rep['latency_days']['mean']:.3f}, p95 {rep['latency_days']['p95']:.3f}, max {rep['latency_days']['max']:.3f}",
             f"- **E2 audit:** chain {_chain(a)}"
             f" · {a['entries']} entries · head `{a['head_hash'][:16]}…` · completeness {a['completeness']:.2%}",
             "- **E3 decisions by reason code:** " + ", ".join(f"{k}: {v}" for k, v in rep["E3_reason_codes"].items()),
             f"- Erasure retrains: {rep['erasure_retrains']} · piggybacked on drift refreshes: {rep['piggyback_rate']:.1%}",
             f"- Compute cost: {rep['compute_cost']:.1f} · exposure: {rep['exposure_request_days']:.1f} request-days (h = {rep['h_used']})"]
    e = rep["E4_energy"]
    if e:
        s = f"- **E4 energy:** {e.get('cpu_s_total', float('nan')):.2f} CPU-s total"
        if e.get("cpu_s_per_erased_request") is not None:
            s += f", {e['cpu_s_per_erased_request']:.4f} CPU-s per erased request"
        if "saving_vs_P0" in e:
            s += f", {e['saving_vs_P0']:.1%} less than immediate retraining"
        if "kwh" in e:
            s += f"; {e['kwh']:.6f} kWh" + (f", {e['g_co2e']:.3f} g CO₂e" if "g_co2e" in e else "") + " (operator-supplied factors)"
        lines.append(s)
    lines += ["", "## Limits", rep["limits"]]
    return "\n".join(lines) + "\n"


def write_report(rep: dict, out_dir: str | Path, stem: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    (out / f"{stem}.md").write_text(to_markdown(rep), encoding="utf-8")
