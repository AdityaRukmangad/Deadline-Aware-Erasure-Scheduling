"""Entry point: python -m erasure.experiments.run_grid --config configs/<name>.yaml

Runs every configured policy on the same trace for each evaluation seed (paired design) and writes
metrics.csv (one row per seed x policy) and summary.csv (mean per policy) next to the run provenance.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from erasure.config import RunConfig, load_config, save_run
from erasure.experiments.sim_config import OracleSpec, SimSpec, parse_sim_spec
from erasure.metrics.core import compute_metrics
from erasure.policies.proposed import FixedKGuard
from erasure.stream.engine import simulate
from erasure.stream.events import Trace
from erasure.theory.offline import offline_optimum, online_full_cost
from erasure.traces.generators import generate_trace
from erasure.utils.seeding import split_seeds


def _mean(vals: list[float]) -> float:
    """Mean over defined values; nan if none (e.g. latency when nothing was erased)."""
    a = np.asarray(vals, dtype=float)
    a = a[~np.isnan(a)]
    return float(a.mean()) if a.size else float("nan")


def run_policy(spec: SimSpec, trace: Trace, pol, report_dir=None) -> tuple[str, dict]:
    """Metrics for one policy on one trace. Oracles (P8) search FixedKGuard(k) over their k values, in hindsight."""
    eparams = spec.engine_params()
    if isinstance(pol, OracleSpec):
        best = None
        for k in pol.k_values:
            m = compute_metrics(simulate(trace, FixedKGuard(k), eparams, profile=True), spec.h)
            if best is None or m["total_cost"] < best[1]["total_cost"]:
                best = (k, m)
        return "P8-best-fixed-k", {**best[1], "P8_k": float(best[0])}
    res = simulate(trace, pol, eparams, estimators=spec.make_estimators(), profile=True)
    m = compute_metrics(res, spec.h)
    if report_dir is not None:
        from erasure.ledger.report import build_report, write_report
        write_report(build_report(res, m, spec.h), report_dir, pol.name)
    return pol.name, m


def m7_ratio(spec: SimSpec, trace: Trace, pol, opt) -> float:
    """M7 = full online cost / P* (or its LP lower bound). For the P8 oracle, k is re-chosen on this trace."""
    if not math.isfinite(opt.value) or opt.value <= 0:
        return math.nan
    eparams = spec.engine_params()
    if isinstance(pol, OracleSpec):
        costs = [online_full_cost(simulate(trace, FixedKGuard(k), eparams), spec.h, opt.excluded)
                 for k in pol.k_values]
        alg = min(costs)
    else:
        alg = online_full_cost(simulate(trace, pol, eparams, estimators=spec.make_estimators()), spec.h, opt.excluded)
    return alg / opt.value if math.isfinite(alg) else math.nan


def tune_policies(spec: SimSpec, tune_traces: list[Trace]) -> list[dict]:
    """Choose each policy's kwargs on the tuning traces only (spec section 8: never tune on evaluation seeds).

    Rule: lowest mean total cost among combinations with zero SLA violations on every tuning trace;
    if none is violation-free, lowest mean violation rate, then lowest cost.
    """
    out = []
    for i, (pid, _, grid) in enumerate(spec.policies):
        combos = spec.tune_combos(i)
        if len(combos) == 1:
            out.append({"policy": pid, "kwargs": combos[0], "tuned": [], "scores": []})
            continue
        scores = []
        for kw in combos:
            ms = [run_policy(spec, tr, spec.make_policy(pid, kw))[1] for tr in tune_traces]
            scores.append((float(np.mean([m["M3_sla_violation_rate"] for m in ms])),
                           float(np.mean([m["total_cost"] for m in ms])), kw))
        viol, cost, best = min(scores, key=lambda x: (x[0] > 0, x[0], x[1]))
        out.append({"policy": pid, "kwargs": best, "tuned": [g[0] for g in grid],
                    "scores": [{"kwargs": kw, "violation_rate": v, "total_cost": c} for v, c, kw in scores]})
    return out


def run(cfg: RunConfig, output_dir: str | None = None, seed_set: str = "eval") -> Path:
    """seed_set="tune" evaluates on the tuning seeds instead (used only for tuning experiments, e.g. choosing
    the λ̂ window; never for reported results)."""
    spec = parse_sim_spec(cfg.params)
    tune, evals = split_seeds(cfg.seed, cfg.n_tune_seeds, cfg.n_eval_seeds)
    if seed_set == "tune":
        evals = tune
    elif seed_set != "eval":
        raise ValueError(f"seed_set must be 'eval' or 'tune', got {seed_set!r}")
    run_dir = save_run(cfg, output_dir)
    (run_dir / "seeds.json").write_text(json.dumps({"tune": tune, "eval": evals}, indent=2), encoding="utf-8")

    tcfg = spec.trace_config()
    chosen = tune_policies(spec, [generate_trace(tcfg, s) for s in tune])
    (run_dir / "tuning.json").write_text(json.dumps(chosen, indent=2, default=str), encoding="utf-8")

    rows: list[dict] = []
    for seed in evals:
        trace = generate_trace(tcfg, seed)
        m7_trace = opt = None
        if spec.m7 is not None:
            m7_trace = generate_trace(spec.m7_trace_config(), seed)
            opt = offline_optimum(m7_trace, spec.rho, spec.rho_refresh, spec.c_a, spec.c_s, spec.h,
                                  relax=bool(spec.m7.get("relax", False)), time_limit=spec.m7.get("time_limit"))
        for i, (pid, _, _) in enumerate(spec.policies):
            pol = spec.make_policy(pid, chosen[i]["kwargs"])
            name, m = run_policy(spec, trace, pol, report_dir=run_dir / "reports" if seed == evals[0] else None)
            tuned = {f"tuned_{k}": v for k, v in chosen[i]["kwargs"].items() if k in chosen[i]["tuned"]}
            if opt is not None:
                m["M7_ratio"] = m7_ratio(spec, m7_trace, pol, opt)
                m["M7_opt_exact"] = float(opt.exact)
                m["M7_opt_value"] = opt.value
            rows.append({"seed": seed, "policy": name, **m, **tuned})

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
