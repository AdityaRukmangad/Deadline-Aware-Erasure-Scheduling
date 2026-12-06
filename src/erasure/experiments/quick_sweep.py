"""Quick pilot sweep: where does P5 beat the strong simple baselines? (pilot, NOT a paper result)

python -m erasure.experiments.quick_sweep [--out results] [--n-eval 5] [--n-tune 3]

Cells: λΔ ∈ {5, 50, 500} × arrival ∈ {poisson, mmpp 20x} × refresh ∈ {none, rare 0.1/d, frequent 0.3/d}, Δ = 7 d.
Baselines P1/P2 tuned on tuning seeds with grids scaled to λΔ. Writes one run directory per cell
(full provenance, via run_grid.run) and a combined quick_sweep.csv.
"""

from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from erasure.config import RunConfig
from erasure.experiments.run_grid import run

DELTA = 7.0
LAM_DELTA = (5, 50, 500)
ARRIVALS = {"poisson": {"arrival": "poisson"}, "mmpp20": {"arrival": "mmpp", "burst_factor": 20.0}}
REFRESH = {"none": 0.0, "rare": 0.1, "frequent": 0.3}


def k_grid(lam_delta: float, n: int) -> list[int]:
    return sorted({int(round(x)) for x in np.geomspace(1, max(2.0, 1.5 * lam_delta), n)})


def cell_config(lam_delta: int, arrival: str, refresh: str, seed: int, n_eval: int, n_tune: int) -> RunConfig:
    lam = lam_delta / DELTA
    horizon = 365.0 if lam_delta <= 50 else 90.0
    policies = [
        {"id": "P0"},
        {"id": "P1", "T": 3.0, "tune": {"T": [round(f * DELTA, 3) for f in (0.1, 0.25, 0.5, 0.75, 0.95)]}},
        {"id": "P2", "k": 7, "tune": {"k": k_grid(lam_delta, 10)}},
        {"id": "P3"},
        {"id": "P5", "k_rule": "static", "name": "P5-static-k"},
        {"id": "P5", "trigger": "count", "name": "P5-count"},
        {"id": "P5"},
        {"id": "P7"},
        {"id": "P9"},
        {"id": "P8", "k_values": k_grid(lam_delta, 16)},
    ]
    params = {
        "S": 20, "cost": {"c_a": 5.0, "c_s": 1.0, "h": 0.5}, "rho": round(0.02 * DELTA, 6), "rho_refresh": 0.5,
        # λ̂ window: EstimatorConfig default (D15: 1 d). Pilots dated 2026-12-06 pinned 7 d.
        "estimator": {"mu_window": 60.0, "mu_prior": 0.0},
        "trace": {"horizon": horizon, "lam": lam, "targets": "uniform", "deadline_tiers": [[DELTA, 1.0]],
                  "refresh_rate": REFRESH[refresh], **ARRIVALS[arrival]},
        "policies": policies,
    }
    return RunConfig(name=f"quick_sweep__ld{lam_delta}__{arrival}__{refresh}", seed=seed,
                     n_eval_seeds=n_eval, n_tune_seeds=n_tune, params=params)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--n-eval", type=int, default=5)
    ap.add_argument("--n-tune", type=int, default=3)
    a = ap.parse_args(argv)
    rows = []
    for ld, arr, ref in itertools.product(LAM_DELTA, ARRIVALS, REFRESH):
        run_dir = run(cell_config(ld, arr, ref, a.seed, a.n_eval, a.n_tune), a.out)
        for r in csv.DictReader(open(run_dir / "summary.csv", encoding="utf-8")):
            rows.append({"lam_delta": ld, "arrival": arr, "refresh": ref, "run_dir": str(run_dir), **r})
        print(f"done λΔ={ld} {arr} {ref} -> {run_dir}", flush=True)
    out = Path(a.out) / "quick_sweep.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
