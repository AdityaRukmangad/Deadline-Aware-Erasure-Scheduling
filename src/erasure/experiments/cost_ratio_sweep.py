"""Decision (a): savings as a function of the setup/per-shard cost ratio c_a/c_s (pilot, NOT a paper result).

python -m erasure.experiments.cost_ratio_sweep [--out results]

Reuses the quick-sweep cell definition (Δ = 7 d, S = 20, h = 0.5, c_s = 1) and varies c_a ∈ {0, 0.5, 5, 50}
for λΔ ∈ {50, 500} × arrivals ∈ {poisson, mmpp20}, rare refreshes. Writes cost_ratio_sweep.csv.
"""

from __future__ import annotations

import argparse
import csv
import itertools
from dataclasses import replace
from pathlib import Path

from erasure.experiments.quick_sweep import cell_config
from erasure.experiments.run_grid import run

C_A = (0.0, 0.5, 5.0, 50.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--n-eval", type=int, default=5)
    ap.add_argument("--n-tune", type=int, default=3)
    a = ap.parse_args(argv)
    rows = []
    for ld, arr, c_a in itertools.product((50, 500), ("poisson", "mmpp20"), C_A):
        cfg = cell_config(ld, arr, "rare", a.seed, a.n_eval, a.n_tune)
        params = dict(cfg.params, cost={"c_a": c_a, "c_s": 1.0, "h": 0.5})
        cfg = replace(cfg, name=f"cost_ratio__ld{ld}__{arr}__ca{c_a:g}", params=params)
        run_dir = run(cfg, a.out)
        for r in csv.DictReader(open(run_dir / "summary.csv", encoding="utf-8")):
            rows.append({"lam_delta": ld, "arrival": arr, "c_a": c_a, "run_dir": str(run_dir), **r})
        print(f"done λΔ={ld} {arr} c_a={c_a}", flush=True)
    out = Path(a.out) / "cost_ratio_sweep.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
