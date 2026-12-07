"""Aggregate real-training run directories into one summary JSON (for the paper and the archive).

python -m erasure.experiments.real_summary --out results_archive/real/summary.json <run_dir> [<run_dir> ...]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def summarise(run_dir: Path) -> dict:
    rows = list(csv.DictReader(open(run_dir / "metrics.csv", encoding="utf-8")))
    cfg = json.loads(json.dumps(__import__("yaml").safe_load(open(run_dir / "config.yaml", encoding="utf-8"))))
    cal = json.load(open(run_dir / "calibration.json", encoding="utf-8"))
    m10 = json.load(open(run_dir / "m10_real.json", encoding="utf-8"))
    sched = json.load(open(run_dir / "schedules.json", encoding="utf-8"))
    meta = json.load(open(run_dir / "meta.json", encoding="utf-8"))
    pols = sorted({r["policy"] for r in rows})
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else float("nan")  # noqa: E731
    per = {}
    for p in pols:
        rs = [r for r in rows if r["policy"] == p]
        per[p] = {k: float(np.nanmean([f(r, k) for r in rs])) for k in (
            "real_erasure_cpu_s", "M8_prequential_accuracy", "M8_prequential_auc", "M9_failures",
            "M3_sla_violation_rate", "E2_chain_ok", "E2_completeness_verified", "D14_mean_abs_shift_days",
            "real_erasure_retrains", "M6_piggyback_rate")}
    p0 = next(v["real_erasure_cpu_s"] for p, v in per.items() if p.startswith("P0"))
    acc = [v["M8_prequential_accuracy"] for v in per.values()]
    return {
        "run_dir": str(run_dir), "git_commit": meta["git_commit"], "dataset": cfg["params"]["dataset"],
        "dataset_kwargs": cfg["params"].get("dataset_kwargs", {}), "learner": cfg["params"]["learner"],
        "seeds": len(sched), "refreshes_per_seed": float(np.mean([len(v["refreshes"]) for v in sched.values()])),
        "calibration_cpu": cal.get("cpu_s"), "m10_out_of_sample": {p: v["rel_error"] for p, v in m10.get("policies", {}).items()},
        "policies": per,
        "cpu_saving_vs_P0": {p: 1 - v["real_erasure_cpu_s"] / p0 for p, v in per.items() if not p.startswith("P0")},
        "accuracy_spread_pp": 100 * (max(acc) - min(acc)),
        "M9_failures_total": float(sum(f(r, "M9_failures") for r in rows)),
        "max_violation_guarded": max(v["M3_sla_violation_rate"] for p, v in per.items() if not p.startswith("P0")),
        "D14_mean_shift_days": float(np.nanmean([v["D14_mean_abs_shift_days"] for v in per.values()])),
        "D14_max_shift_days": float(np.nanmax([f(r, "D14_max_abs_shift_days") for r in rows])),
        "D14_missed": float(sum(f(r, "D14_missed") for r in rows if r["policy"].startswith("P5"))),
        "D14_segments": float(sum(f(r, "D14_segments") for r in rows if r["policy"].startswith("P5"))),
        "E2_all_chains_ok": all(v["E2_chain_ok"] == 1.0 for v in per.values()),
        "E2_min_completeness_verified": min(v["E2_completeness_verified"] for v in per.values()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("run_dirs", nargs="+")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([summarise(Path(d)) for d in a.run_dirs], indent=2), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
