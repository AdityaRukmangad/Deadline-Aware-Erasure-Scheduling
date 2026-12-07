"""Real-training mode (D14): schedule with the engine, then replay the schedule on a real SISA model.

python -m erasure.experiments.real_harness --config configs/real_<name>.yaml

Pipeline per seed:
 1. Dataset -> ordered record stream (data.streams).
 2. ADWIN on the refresh-only model -> refresh start times (stream.drift).        [shared by all policies]
 3. Poisson erasure requests; each targets a uniformly random record that is in the deployed model's
    training window at request time and not yet requested; request shard = that record's shard.
 4. Engine + policy -> schedule (erasure retrains: shards + requests; refreshes).
 5. Replay on the real ensemble, in start-time order:
      refresh at R   : rebuild all shards on the last W records arrived by R minus every requested record seen by R
      erasure retrain: rebuild the scheduled shards on their members minus every requested record seen so far
    and measure CPU seconds and sample-passes per rebuild. (A rebuild drops every known requested record in
    that shard, not only the batch's, so real erasure can be earlier than the engine's accounting: the
    engine's latency/exposure figures are conservative.)
 6. M9: after each event, every request whose erasure completed by then has its record absent from every
    shard; each rebuilt shard equals a fresh fit (checked by construction + tests/test_sisa.py). Split by route:
    'refresh-window' (record outside the refresh window anyway), 'refresh-excluded', 'retrain'.
 7. M8: prequential accuracy / AUC of the replayed model on records arriving between events.
 8. Calibration: least squares of CPU seconds (and sample-passes) per erasure retrain on #shards rebuilt.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from erasure.config import RunConfig, load_config, save_run
from erasure.data.loaders import Dataset, load_acsincome, load_adult, load_covertype
from erasure.data.streams import RecordStream, build_stream
from erasure.experiments.sim_config import POLICIES, COST_AWARE
from erasure.ledger.report import build_report, energy_block, write_report
from erasure.metrics.core import compute_metrics
from erasure.models.pipeline import PipelineConfig, RetrainPipeline
from erasure.models.sisa import ShardedEnsemble, make_learner, shard_of
from erasure.stream.drift import detect_refreshes
from erasure.stream.engine import EngineParams, simulate
from erasure.stream.estimators import EstimatorConfig, Estimators
from erasure.stream.events import Request, Trace
from erasure.utils.seeding import child_rng, split_seeds


@dataclass(frozen=True)
class RealSpec:
    dataset: str
    dataset_kwargs: dict
    records_per_day: float
    n_records: int | None
    W: int
    S: int
    learner: str
    adwin_delta: float
    cooldown: float
    req_rate: float  # erasure requests per day
    delta: float
    rho: float
    rho_refresh: float
    c_a: float
    c_s: float
    h: float
    policies: list
    estimator: dict
    pipeline: dict  # PipelineConfig fields; {} = defaults (load + validate + deploy)
    threads: int  # BLAS/OpenMP threads; 1 = stable CPU timing (spinning worker threads inflate process_time)
    energy: dict  # {"watts_per_core": float|None, "grid_g_co2_per_kwh": float|None} (D24; null = not reported)


def parse_real_spec(p: dict) -> RealSpec:
    allowed = {f for f in RealSpec.__dataclass_fields__}
    unknown = set(p) - allowed
    if unknown:
        raise ValueError(f"unknown keys in params: {sorted(unknown)}")
    d = {"dataset_kwargs": {}, "n_records": None, "adwin_delta": 0.002, "cooldown": 1.0, "estimator": {},
         "pipeline": {}, "threads": 1, "energy": {}, **p}
    return RealSpec(**d)


def load_dataset(name: str, kwargs: dict) -> Dataset:
    if name == "adult":
        return load_adult(**kwargs)
    if name == "covertype":
        return load_covertype(**kwargs)
    if name == "acsincome":
        kw = {k: tuple(v) if isinstance(v, list) else v for k, v in kwargs.items()}
        return load_acsincome(**kw)
    raise ValueError(f"unknown dataset {name!r}")


def window_at(stream: RecordStream, refreshes: list[float], t0: float, t: float, W: int) -> np.ndarray:
    """Training window of the model deployed at time t (latest refresh <= t, else the initial window)."""
    last = max([r for r in refreshes if r <= t], default=t0)
    return stream.window(last, W)


def make_requests(stream: RecordStream, refreshes: list[float], t0: float, spec: RealSpec, seed: int) -> list[Request]:
    rng = child_rng(seed, "real-requests")
    horizon = float(stream.t_arrival[-1])
    n = rng.poisson(spec.req_rate * (horizon - t0))
    times = np.sort(rng.uniform(t0, horizon, n))
    requested: set[int] = set()
    out: list[tuple[int, float]] = []
    for t in times:
        cand = window_at(stream, refreshes, t0, float(t), spec.W)
        cand = cand[~np.isin(cand, list(requested))] if requested else cand
        if len(cand) == 0:
            continue
        rid = int(rng.choice(cand))
        requested.add(rid)
        out.append((rid, float(t)))
    shards = shard_of(np.array([r for r, _ in out], dtype=np.int64), spec.S, seed) if out else []
    return [Request(req_id=rid, t_event=t, t_seen=t, shard=int(s), delta=spec.delta)
            for (rid, t), s in zip(out, shards)]


def adwin_consistency(errors: np.ndarray, times: np.ndarray, refreshes: list[float], t0: float,
                      delta: float, cooldown: float) -> dict:
    """D14 check: run ADWIN on the replayed model's prequential errors (erasure retrains included) and compare
    its first detection in each segment with the scheduled refresh (found on the refresh-only model)."""
    from river.drift import ADWIN

    bounds = [t0] + sorted(refreshes)
    shifts, missed = [], 0
    for j in range(1, len(bounds)):
        lo, hi = bounds[j - 1], bounds[j]
        nxt = bounds[j + 1] if j + 1 < len(bounds) else float(times[-1]) if len(times) else hi
        sel = (times > lo) & (times <= nxt)
        det = ADWIN(delta=delta)
        found = None
        for e, t in zip(errors[sel], times[sel]):
            det.update(int(e))
            if det.drift_detected and t - lo >= cooldown:
                found = float(t)
                break
        if found is None:
            missed += 1
        else:
            shifts.append(found - hi)
    return {"D14_segments": float(len(bounds) - 1), "D14_missed": float(missed),
            "D14_mean_abs_shift_days": float(np.mean(np.abs(shifts))) if shifts else float("nan"),
            "D14_max_abs_shift_days": float(np.max(np.abs(shifts))) if shifts else float("nan")}


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else math.nan


def replay(ds: Dataset, stream: RecordStream, res, reqs: list[Request], t0: float, spec: RealSpec, seed: int) -> dict:
    """Execute the engine's schedule on the real ensemble; return measured costs, M8, M9."""
    ens = ShardedEnsemble(S=spec.S, learner=make_learner(spec.learner), seed=seed)
    ens.fit_all(stream.window(t0, spec.W), ds.X, ds.y)
    pipe = RetrainPipeline(ens, ds.X, ds.y, PipelineConfig(**spec.pipeline))
    steps = []  # StepTimes per erasure retrain
    by_id = {r.req_id: r for r in reqs}
    events = sorted(res.retrains, key=lambda b: (b.start, 0 if b.kind == "refresh" else 1))
    completed: list[tuple[float, int, str]] = []  # (erasure time, record id, route), in execution order
    m9_fail = 0
    m9_checks = {"retrain": 0, "refresh-excluded": 0, "refresh-window": 0}
    erasure_costs = []  # (n_shards, cpu_s, sample_passes)
    refresh_cpu = 0.0
    preds, ys, ts = [], [], []
    t_prev = t0

    def score_until(t: float) -> None:
        nonlocal t_prev
        lo = int(np.searchsorted(stream.t_arrival, t_prev, side="right"))
        hi = int(np.searchsorted(stream.t_arrival, t, side="right"))
        if hi > lo:
            ids = stream.order[lo:hi]
            preds.append(ens.predict_proba(ds.X[ids])); ys.append(ds.y[ids]); ts.append(stream.t_arrival[lo:hi])
        t_prev = max(t_prev, t)

    for b in events:
        score_until(b.start)
        seen = {rid for rid, r in by_id.items() if r.t_seen <= b.start}
        arrived = stream.arrived_by(b.start)
        if b.kind == "refresh":
            win = stream.window(b.start, spec.W)
            keep = win[~np.isin(win, list(seen))] if seen else win
            sh = shard_of(keep, spec.S, seed)
            refresh_cpu += pipe.retrain({s: keep[sh == s] for s in range(spec.S)}, arrived).cpu_total
            win_set = set(win.tolist())
            for rid in b.req_ids:
                completed.append((b.end, rid, "refresh-excluded" if rid in win_set else "refresh-window"))
        else:
            members = {}
            for s in b.shards:
                keep = ens.members.get(s, np.empty(0, dtype=np.int64))
                members[s] = keep[~np.isin(keep, list(seen))] if seen else keep
            st = pipe.retrain(members, arrived)
            steps.append(st)
            erasure_costs.append((len(b.shards), st.cpu_total, st.sample_passes, st.wall_total))
            for rid in b.req_ids:
                completed.append((b.end, rid, "retrain"))
        # M9 at completion: this event's requests are absent from every shard right after it runs;
        # E2: a passing check is written to the ledger as a 'verified' entry
        for t_done, rid, route in completed[len(completed) - len(b.req_ids):]:
            m9_checks[route] += 1
            if ens.contains(rid):
                m9_fail += 1
            else:
                res.ledger.append(t_done, rid, "verified", f"absent from all shards;route={route}")
    score_until(float(stream.t_arrival[-1]))
    for _, rid, route in completed:  # persistence: still absent at the end of the stream
        m9_checks[route] += 1
        if ens.contains(rid):
            m9_fail += 1

    pipe.close()
    p = np.concatenate(preds) if preds else np.empty(0)
    y = np.concatenate(ys) if ys else np.empty(0)
    tt = np.concatenate(ts) if ts else np.empty(0)
    refreshes = sorted(b.start for b in res.retrains if b.kind == "refresh")
    d14 = adwin_consistency(((p >= 0.5) != y).astype(np.int8), tt, refreshes, t0, spec.adwin_delta, spec.cooldown)
    out = {
        "M8_prequential_accuracy": float(np.mean((p >= 0.5) == y)) if len(y) else math.nan,
        "M8_prequential_auc": _auc(y, p) if len(y) else math.nan,
        "M9_failures": float(m9_fail),
        **{f"M9_checks_{k}": float(v) for k, v in m9_checks.items()},
        "real_erasure_cpu_s": float(sum(c[1] for c in erasure_costs)),
        "real_erasure_sample_passes": float(sum(c[2] for c in erasure_costs)),
        "real_refresh_cpu_s": refresh_cpu,
        "real_erasure_retrains": float(len(erasure_costs)),
        "real_erasure_wall_s": float(sum(c[3] for c in erasure_costs)),
        **d14,
        "E2_chain_ok": float(res.ledger.verify()[0]),
        "E2_completeness_verified": res.ledger.completeness([r.req_id for r in reqs if r.t_event <= res.trace.horizon],
                                                            require_verified=True),
        **{f"real_step_mean_{k}_s": float(np.mean([getattr(t, k) for t in steps])) if steps else math.nan
           for k in ("load", "fit", "validate", "deploy")},
    }
    return {"metrics": out, "erasure_costs": erasure_costs}


def calibrate(costs: list[tuple]) -> dict:
    """Least squares: cost per erasure retrain = a + b * n_shards, for CPU s, sample-passes and (if present) wall s.
    Each cost tuple is (n_shards, cpu_s, sample_passes[, wall_s])."""
    if len(costs) < 3 or len({c[0] for c in costs}) < 2:
        return {"n": len(costs), "note": "not enough variation in #shards to calibrate"}
    x = np.array([c[0] for c in costs], dtype=float)
    A = np.column_stack([np.ones_like(x), x])
    out = {"n": len(costs)}
    names = ((1, "cpu_s"), (2, "sample_passes"), (3, "wall_s"))
    for j, name in names[: len(costs[0]) - 1]:
        yv = np.array([c[j] for c in costs], dtype=float)
        coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
        resid = yv - A @ coef
        r2 = 1 - resid.var() / yv.var() if yv.var() > 0 else math.nan
        out[name] = {"c_a": float(coef[0]), "c_s": float(coef[1]), "r2": float(r2)}
    return out


def m10_out_of_sample(costs_by_policy: dict[str, list[tuple]], fit_on: tuple[str, ...]) -> dict:
    """Real-mode M10: calibrate (c_a, c_s) in CPU s on retrains of `fit_on` policies only, then predict each other
    policy's total measured erasure CPU from its #shards per retrain. Returns relative errors."""
    train = [c for p, cs in costs_by_policy.items() if any(p.startswith(f) for f in fit_on) for c in cs]
    cal = calibrate(train)
    if "cpu_s" not in cal:
        return {"calibration": cal}
    a, b = cal["cpu_s"]["c_a"], cal["cpu_s"]["c_s"]
    out = {"calibration": cal, "fit_on": list(fit_on), "policies": {}}
    for p, cs in costs_by_policy.items():
        if not cs or any(p.startswith(f) for f in fit_on):
            continue
        measured = sum(c[1] for c in cs)
        predicted = sum(a + b * c[0] for c in cs)
        out["policies"][p] = {"measured_cpu_s": measured, "predicted_cpu_s": predicted,
                              "rel_error": (predicted - measured) / measured if measured > 0 else float("nan")}
    return out


def run_real(cfg: RunConfig, output_dir: str | None = None) -> Path:
    from threadpoolctl import threadpool_limits

    spec = parse_real_spec(cfg.params)
    with threadpool_limits(limits=spec.threads):
        return _run_real(cfg, spec, output_dir)


def _run_real(cfg: RunConfig, spec: RealSpec, output_dir: str | None) -> Path:
    _, evals = split_seeds(cfg.seed, cfg.n_tune_seeds, cfg.n_eval_seeds)
    run_dir = save_run(cfg, output_dir)
    ds = load_dataset(spec.dataset, spec.dataset_kwargs)
    (run_dir / "dataset.json").write_text(json.dumps({"name": ds.name, "shape": list(ds.X.shape), **ds.meta},
                                                    indent=2, default=str), encoding="utf-8")
    rows, all_costs, scheds = [], [], {}
    costs_by_policy: dict[str, list[tuple]] = {}
    for seed in evals:
        stream = build_stream(ds, spec.records_per_day, seed, spec.n_records)
        sched = detect_refreshes(ds, stream, spec.S, make_learner(spec.learner), seed, spec.W,
                                 spec.adwin_delta, spec.cooldown)
        reqs = make_requests(stream, sched.refresh_starts, sched.t0, spec, seed)
        horizon = float(stream.t_arrival[-1])
        trace = Trace(tuple(reqs), tuple(sched.refresh_starts), horizon, spec.S, {"seed": seed})
        eparams = EngineParams(spec.rho, spec.rho_refresh, spec.c_a, spec.c_s, run_until=horizon + spec.delta + 1)
        scheds[seed] = {"t0": sched.t0, "refreshes": sched.refresh_starts, "n_requests": len(reqs),
                        "prequential_error_refresh_only": sched.prequential_error}
        seed_runs = []
        for p in spec.policies:
            p = dict(p)
            pid = p.pop("id")
            if pid in COST_AWARE:
                p = {"h": spec.h, "c_a": spec.c_a, "c_s": spec.c_s, **p}
            pol = POLICIES[pid](**p)
            est = Estimators(EstimatorConfig(**spec.estimator), nominal_lam=spec.req_rate)
            res = simulate(trace, pol, eparams, estimators=est)
            sim_m = compute_metrics(res, spec.h)
            rep = replay(ds, stream, res, reqs, sched.t0, spec, seed)
            all_costs += rep["erasure_costs"]
            costs_by_policy.setdefault(pol.name, []).extend(rep["erasure_costs"])
            rows.append({"seed": seed, "policy": pol.name, **sim_m, **rep["metrics"]})
            seed_runs.append((pol.name, res, sim_m, rep["metrics"]))
        p0_cpu = next((m["real_erasure_cpu_s"] for n, _, _, m in seed_runs if n.startswith("P0")), None)
        for name, res, sim_m, real_m in seed_runs:
            erased = sum(1 for o in res.outcomes.values() if o.via)
            en = energy_block(real_m["real_erasure_cpu_s"], erased, p0_cpu, spec.energy.get("watts_per_core"),
                              spec.energy.get("grid_g_co2_per_kwh"))
            write_report(build_report(res, sim_m, spec.h, en), run_dir / "reports", f"seed{seed}_{name}")
    (run_dir / "schedules.json").write_text(json.dumps(scheds, indent=2), encoding="utf-8")
    (run_dir / "calibration.json").write_text(json.dumps(calibrate(all_costs), indent=2), encoding="utf-8")
    (run_dir / "m10_real.json").write_text(json.dumps(m10_out_of_sample(costs_by_policy, ("P0", "P3")), indent=2), encoding="utf-8")
    keys = sorted({k for r in rows for k in r} - {"seed", "policy"})
    with open(run_dir / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["seed", "policy", *keys])
        w.writeheader()
        w.writerows(rows)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output-dir", default=None)
    a = ap.parse_args(argv)
    print(run_real(load_config(a.config), a.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
