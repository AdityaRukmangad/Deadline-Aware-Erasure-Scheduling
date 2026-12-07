"""M11: controller throughput and decision latency over a replayed log (pilot).

python -m erasure.experiments.throughput [--lam-delta 500] [--horizon 90] [--out results]

Writes the trace to a JSONL log, reads it back (replay source), runs each policy with per-decision timing,
and reports events/s of the whole controller loop and p50/p95/p99/max decision latency. M11 target
(spec section 8): scheduler overhead < 1% of retrain time; compare against measured retrain wall time.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from erasure.experiments.sim_config import parse_sim_spec
from erasure.experiments.quick_sweep import cell_config
from erasure.stream.engine import simulate
from erasure.stream.replay import read_trace, write_trace
from erasure.traces.generators import generate_trace


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lam-delta", type=int, default=500)
    ap.add_argument("--arrival", default="mmpp20")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=20261211)
    a = ap.parse_args(argv)
    cfg = cell_config(a.lam_delta, a.arrival, "frequent", a.seed, 1, 1)
    params = dict(cfg.params, policies=[{"id": "P3"}, {"id": "P5"}, {"id": "P7"}, {"id": "P9"}])
    spec = parse_sim_spec(params)
    out_dir = Path(a.out) / "throughput"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "trace.jsonl"
    write_trace(generate_trace(spec.trace_config(), a.seed), log)
    trace = read_trace(log)
    results = {"n_requests": len(trace.requests), "n_refreshes": len(trace.refresh_starts), "policies": {}}
    for pol in spec.build_policies():
        t0 = time.perf_counter()
        res = simulate(trace, pol, spec.engine_params(), estimators=spec.make_estimators(), profile=True)
        wall = time.perf_counter() - t0
        lat = np.array(res.decide_latencies) * 1e6
        results["policies"][pol.name] = {
            "events": res.n_decisions, "events_per_s": res.n_decisions / wall,
            "decision_us_p50": float(np.percentile(lat, 50)), "decision_us_p95": float(np.percentile(lat, 95)),
            "decision_us_p99": float(np.percentile(lat, 99)), "decision_us_max": float(lat.max()),
            "decide_total_s": res.decide_seconds,
        }
    (out_dir / "throughput.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
