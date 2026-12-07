"""Phase 4 grid runner: factorial core + one-at-a-time sensitivity cells, run in parallel.

python -m erasure.experiments.grid --config configs/phase4_<name>.yaml [--workers 4] [--seed-set eval|tune]

Config (RunConfig; grid definition under params):
  params:
    base:        cell factors (see CELL_DEFAULTS)
    axes:        {factor: [values]}   full factorial around base
    sensitivity: [{factor: value, ...}, ...]   extra cells = base overridden (one-at-a-time)
    extra_policies: [policy dicts]    appended to the standard policy set (ablations)
    standard_policies: true|false
    m7_max_lam_delta: compute M7 (P*) in cells with λΔ <= this (null = never)
    m7_exact_max_lam_delta: exact MILP up to this λΔ, LP lower bound above it (default: same as m7_max_lam_delta)
Each cell becomes a run_grid RunConfig (full provenance per cell). Output: <out>/<name>/grid_metrics.csv
(one row per cell x seed x policy, cell factors included) and grid_cells.json.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from erasure.config import RunConfig, load_config, save_run

CELL_DEFAULTS = {
    "S": 20, "delta": 7.0, "lam_delta": 50, "arrival": "poisson", "targets": "uniform",
    "refresh_per_delta": 0.0, "c_a": 5.0, "c_s": 1.0, "h": 0.5, "rho_frac": 0.02, "rho_refresh_frac": 0.07,
    "tiers": "single", "lam_bias": 1.0, "lam_window": None, "target_requests": 2000,
}
ARRIVALS = {"poisson": {"arrival": "poisson"}, "mmpp5": {"arrival": "mmpp", "burst_factor": 5.0},
            "mmpp20": {"arrival": "mmpp", "burst_factor": 20.0}}


def k_grid(lam_delta: float, n: int) -> list[int]:
    return sorted({int(round(x)) for x in np.geomspace(1, max(2.0, 1.5 * lam_delta), n)})


def standard_policies(cell: dict) -> list[dict]:
    d, ld = cell["delta"], cell["lam_delta"]
    return [
        {"id": "P0"},
        {"id": "P1", "T": round(0.5 * d, 4), "tune": {"T": [round(f * d, 4) for f in (0.1, 0.25, 0.5, 0.75, 0.95)]}},
        {"id": "P2", "k": 7, "tune": {"k": k_grid(ld, 10)}},
        {"id": "P3"}, {"id": "P5"}, {"id": "P7"}, {"id": "P9"},
        {"id": "P8", "k_values": k_grid(ld, 16)},
    ]


def cell_params(cell: dict, std: bool, extra: list[dict], m7_max: float | None,
                m7_exact_max: float | None = None) -> dict:
    c = {**CELL_DEFAULTS, **cell}
    unknown = set(c) - set(CELL_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown cell factors {sorted(unknown)}")
    d = float(c["delta"])
    lam = c["lam_delta"] / d
    horizon = float(np.clip(c["target_requests"] / lam, 10 * d, 365.0))
    tiers = [[d, 1.0]] if c["tiers"] == "single" else [[d / 7.0, 0.3], [d, 0.7]]
    est = {"mu_window": 60.0, "mu_prior": 0.0, "lam_bias": c["lam_bias"]}
    if c["lam_window"] is not None:
        est["lam_window"] = c["lam_window"]
    params = {
        "S": int(c["S"]), "cost": {"c_a": float(c["c_a"]), "c_s": float(c["c_s"]), "h": float(c["h"])},
        "rho": round(c["rho_frac"] * d, 6), "rho_refresh": round(c["rho_refresh_frac"] * d, 6), "estimator": est,
        "trace": {"horizon": horizon, "lam": lam, "targets": c["targets"], "deadline_tiers": tiers,
                  "refresh_rate": c["refresh_per_delta"] / d, **ARRIVALS[c["arrival"]]},
        "policies": (standard_policies(c) if std else []) + list(extra),
    }
    if m7_max is not None and c["lam_delta"] <= m7_max:
        exact_max = m7_max if m7_exact_max is None else m7_exact_max
        params["m7"] = {"relax": bool(c["lam_delta"] > exact_max), "time_limit": 120}
    return params


def expand_cells(grid: dict) -> list[dict]:
    base = dict(grid.get("base", {}))
    axes = grid.get("axes", {})
    cells = [dict(base, **dict(zip(axes, vals))) for vals in itertools.product(*axes.values())] if axes else [base]
    for over in grid.get("sensitivity", []):
        cells.append(dict(base, **over))
    seen, out = set(), []
    for c in cells:  # de-duplicate (a sensitivity cell may coincide with a factorial cell)
        key = json.dumps({**CELL_DEFAULTS, **c}, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def cell_name(cell: dict) -> str:
    return "__".join(f"{k}{v}" for k, v in sorted(cell.items()))


def _run_cell(args) -> list[dict]:
    from erasure.experiments.run_grid import run

    cell, rc_kwargs, out, seed_set = args
    run_dir = run(RunConfig(**rc_kwargs), out, seed_set=seed_set)
    rows = []
    for r in csv.DictReader(open(run_dir / "metrics.csv", encoding="utf-8")):
        rows.append({**{f"cell_{k}": v for k, v in {**CELL_DEFAULTS, **cell}.items()}, "run_dir": str(run_dir), **r})
    return rows


def run_grid_config(cfg: RunConfig, out: str, workers: int, seed_set: str = "eval") -> Path:
    g = cfg.params
    cells = expand_cells(g)
    top = save_run(cfg, out)
    (top / "grid_cells.json").write_text(json.dumps(cells, indent=2, default=str), encoding="utf-8")
    jobs = []
    for c in cells:
        p = cell_params(c, g.get("standard_policies", True), g.get("extra_policies", []), g.get("m7_max_lam_delta"),
                        g.get("m7_exact_max_lam_delta"))
        rc = dict(name=cell_name(c)[:180], seed=cfg.seed, n_eval_seeds=cfg.n_eval_seeds,
                  n_tune_seeds=cfg.n_tune_seeds, output_dir=str(top / "cells"), params=p)
        jobs.append((c, rc, str(top / "cells"), seed_set))
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, rs in enumerate(ex.map(_run_cell, jobs)):
            rows += rs
            print(f"[{i + 1}/{len(jobs)}] {jobs[i][1]['name']}", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(top / "grid_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return top


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed-set", choices=("eval", "tune"), default="eval")
    a = ap.parse_args(argv)
    print(run_grid_config(load_config(a.config), a.out, a.workers, a.seed_set))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
