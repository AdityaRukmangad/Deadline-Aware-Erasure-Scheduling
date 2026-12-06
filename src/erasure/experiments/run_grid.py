"""Entry point: python -m erasure.experiments.run_grid --config configs/<name>.yaml

Runs every configured policy on the same trace for each evaluation seed (paired design) and writes
metrics.csv (one row per seed x policy) and summary.csv (mean per policy) next to the run provenance.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from erasure.config import RunConfig, load_config, save_run
from erasure.experiments.sim_config import OracleSpec, SimSpec, parse_sim_spec
from erasure.metrics.core import compute_metrics
from erasure.policies.proposed import FixedKGuard
from erasure.stream.engine import simulate
from erasure.stream.events import Trace
from erasure.traces.generators import generate_trace
from erasure.utils.seeding import split_seeds


def _mean(vals: list[float]) -> float:
    """Mean over defined values; nan if none (e.g. latency when nothing was erased)."""
    a = np.asarray(vals, dtype=float)
    a = a[~np.isnan(a)]
    return float(a.mean()) if a.size else float("nan")


def run_policy(spec: SimSpec, trace: Trace, pol) -> tuple[str, dict]:
    """Metrics for one policy on one trace. Oracles (P8) search FixedKGuard(k), k = 1..k_max, in hindsight."""
    eparams = spec.engine_params()
    if isinstance(pol, OracleSpec):
        best = None
        for k in range(1, pol.k_max + 1):
            m = compute_metrics(simulate(trace, FixedKGuard(k), eparams, profile=True), spec.h)
            if best is None or m["total_cost"] < best[1]["total_cost"]:
                best = (k, m)
        return "P8-best-fixed-k", {**best[1], "P8_k": float(best[0])}
    res = simulate(trace, pol, eparams, estimators=spec.make_estimators(), profile=True)
    return pol.name, compute_metrics(res, spec.h)


def run(cfg: RunConfig, output_dir: str | None = None) -> Path:
    spec = parse_sim_spec(cfg.params)
    tune, evals = split_seeds(cfg.seed, cfg.n_tune_seeds, cfg.n_eval_seeds)
    run_dir = save_run(cfg, output_dir)
    (run_dir / "seeds.json").write_text(json.dumps({"tune": tune, "eval": evals}, indent=2))

    rows: list[dict] = []
    tcfg = spec.trace_config()
    for seed in evals:
        trace = generate_trace(tcfg, seed)
        for pol in spec.build_policies():
            name, m = run_policy(spec, trace, pol)
            rows.append({"seed": seed, "policy": name, **m})

    keys = sorted({k for r in rows for k in r} - {"seed", "policy"})
    with open(run_dir / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["seed", "policy", *keys])
        w.writeheader()
        w.writerows(rows)

    by_pol: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_pol[r["policy"]].append(r)
    with open(run_dir / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["policy", "n_seeds", *keys])
        w.writeheader()
        for pol, rs in by_pol.items():
            w.writerow({"policy": pol, "n_seeds": len(rs),
                        **{k: _mean([r.get(k, np.nan) for r in rs]) for k in keys}})
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="path to configs/<name>.yaml")
    parser.add_argument("--output-dir", default=None, help="override config.output_dir")
    args = parser.parse_args(argv)
    print(run(load_config(args.config), args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
