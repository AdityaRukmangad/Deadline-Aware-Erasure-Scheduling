"""Item 3: how far is the renewal-optimal threshold policy (P5's rule with true rates) from the exact optimum,
and what does the optimal policy look like? (numerical evidence for a structural result; not a proof)

python -m erasure.experiments.mdp_study --out docs/theory

For each setting: optimal cost (MDP, Richardson-extrapolated over two time steps), best fixed threshold k
(= renewal k*, evaluated exactly by the renewal formula), the static g(k) threshold, and structure checks of
the optimal policy on the fine grid (monotone in pending count and in age; whether more distinct shards ever
make retraining more attractive; range of the pending-count threshold across shard counts and ages).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from erasure.theory.cost_model import CostParams, k_star_exact
from erasure.theory.mdp import MDPSpec, extrapolated, solve, structure_report, threshold_policy
from erasure.theory.renewal import renewal_curve

DELTA, RHO = 7.0, 0.14
T = DELTA - 2 * RHO


def run_setting(args) -> dict:
    S, c_a, mu, lam = args
    p = CostParams(S=S, lam=lam, h=0.5, c_a=c_a, c_s=1.0)
    N = int(math.ceil(lam * T + 6 * math.sqrt(lam * T) + 10))
    steps = max(50, int(math.ceil(2 * (lam + mu) * T)))  # keeps (lam + mu) * dt <= 0.5
    _, _, opt = extrapolated(p, T, mu, steps, N)
    curve = renewal_curve(N, T, mu, p)
    k_ren = int(np.argmin(curve)) + 1
    k_static = k_star_exact(p).k
    fine = MDPSpec(p, T, mu, dt=T / (2 * steps), N=N)
    act = solve(fine).act
    st = structure_report(fine, act)
    return {"S": S, "c_a": c_a, "mu": mu, "lam": lam, "lam_delta": lam * DELTA, "N": N, "steps": steps,
            "opt": opt, "renewal_k": k_ren, "renewal_cost": float(curve[k_ren - 1]),
            "gap_renewal_vs_opt": float(curve[k_ren - 1] / opt - 1),
            "static_k": k_static, "static_cost": float(curve[min(k_static, N) - 1]),
            "gap_static_vs_opt": float(curve[min(k_static, N) - 1] / opt - 1), "structure": st}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="docs/theory")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    settings = list(itertools.product((5, 20), (0.5, 5.0, 50.0), (0.0, 0.3, 1.0), (2.0, 7.0)))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(run_setting, settings))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "mdp_study.json").write_text(json.dumps(res, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    gaps = [r["gap_renewal_vs_opt"] for r in res]
    L = ["# Exact MDP vs renewal-threshold policy (item 3) — numerical evidence, not a proof", "",
         f"`python -m erasure.experiments.mdp_study` · Δ = {DELTA} d, ρ = {RHO} d (cap T = {T} d), h = 0.5, c_s = 1; "
         "optimal cost by relative value iteration, Richardson-extrapolated over two time steps (validated against the "
         "renewal formula to ≤ 0.01% for threshold policies). The MDP state is (pending n, distinct shards m, age of "
         "oldest); the optimal policy may use all three, a threshold policy uses only n (plus the deadline guard).", "",
         f"**Renewal-threshold gap to the optimum: median {100 * np.median(gaps):.2f}%, max {100 * max(gaps):.2f}% "
         f"over {len(res)} settings.**", "",
         "| S | c_a | μ | λΔ | optimum | renewal k* | gap | static k* | gap | monotone in n (viol.) | monotone in age (viol.) | more shards ⇒ retrain (cases) | n-threshold range |",
         "|" + "---|" * 13]
    for r in res:
        s = r["structure"]
        L.append(f"| {r['S']} | {r['c_a']:g} | {r['mu']:g} | {r['lam_delta']:.0f} | {r['opt']:.3f} | {r['renewal_k']} | "
                 f"{100 * r['gap_renewal_vs_opt']:+.2f}% | {r['static_k']} | {100 * r['gap_static_vs_opt']:+.2f}% | "
                 f"{s['monotone_in_n_violations']}/{s['checks_n']} | {s['monotone_in_age_violations']}/{s['checks_age']} | "
                 f"{s['more_shards_triggers_retrain']}/{s['checks_m']} | {s['threshold_k_min']}–{s['threshold_k_max']} |")
    (out / "mdp_study.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:8]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
