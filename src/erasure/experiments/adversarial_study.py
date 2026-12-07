"""Item 4: do free refreshes change the empirical worst-case ratio? (search evidence, not a proof)

python -m erasure.experiments.adversarial_study --out docs/theory [--restarts 12 --steps 250 --seeds 4]

For each policy (Greedy-D, P5, P9) and each cost setting, the same hill-climbing budget is spent on traces with
no refreshes and with up to 3 free refreshes; ratio = online cost / exact offline optimum (MILP without
capacity, a lower bound on the true optimum, so ratios are upper bounds for the traces found). rho -> 0 so the
single-executor constraint is not what drives the ratio.
"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from erasure.policies.mla import MLAOnlTree
from erasure.policies.proposed import GreedyD, ProposedA
from erasure.stream.estimators import EstimatorConfig, Estimators
from erasure.theory.adversarial import AdversarialSetting, adversarial_search

SETTINGS = {
    "tcp(c_s=0,no deadline)": dict(S=1, delta=1e6, c_a=5.0, c_s=0.0),
    "jrp(S=4,Δ=3)": dict(S=4, delta=3.0, c_a=5.0, c_s=1.0),
    "jrp(S=4,Δ=20)": dict(S=4, delta=20.0, c_a=5.0, c_s=1.0),
}


def _policy(name: str, c_a: float, c_s: float):
    if name == "P7":
        return (lambda: GreedyD(h=0.5, c_a=c_a, c_s=c_s)), None
    if name == "P9":
        return (lambda: MLAOnlTree(h=0.5, c_a=c_a, c_s=c_s)), None
    return (lambda: ProposedA(h=0.5, c_a=c_a, c_s=c_s)), (lambda: Estimators(EstimatorConfig(), nominal_lam=1.0))


def job(args) -> dict:
    pol, setting, refreshes, seed, restarts, steps = args
    cfg = SETTINGS[setting]
    st = AdversarialSetting(S=cfg["S"], delta=cfg["delta"], rho=1e-6, rho_refresh=0.0, c_a=cfg["c_a"], c_s=cfg["c_s"],
                            h=0.5, n_max=10, span=10.0 if cfg["delta"] < 1e5 else 30.0, max_refreshes=refreshes)
    mk, est = _policy(pol, cfg["c_a"], cfg["c_s"])
    best = adversarial_search(mk, st, seed=seed, restarts=restarts, steps=steps, make_estimators=est)
    tr = best["trace"]
    return {"policy": pol, "setting": setting, "max_refreshes": refreshes, "seed": seed, "ratio": best["ratio"],
            "trace": None if tr is None else {"requests": [[r.t_event, r.shard] for r in tr.requests],
                                              "refreshes": list(tr.refresh_starts)}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="docs/theory")
    ap.add_argument("--restarts", type=int, default=12)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    jobs = [(p, s, r, seed, a.restarts, a.steps) for p, s, r, seed in
            itertools.product(("P7", "P5", "P9"), SETTINGS, (0, 3), range(a.seeds))]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(job, jobs))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "adversarial_study.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    L = ["# Adversarial search: do free refreshes change the worst-case ratio? (item 4) — search evidence, not a proof", "",
         f"`python -m erasure.experiments.adversarial_study --restarts {a.restarts} --steps {a.steps} --seeds {a.seeds}` · "
         "h = 0.5, c_a = 5, ρ → 0, ≤ 10 requests per trace; ratio = online cost / exact offline optimum without capacity "
         "(so an upper bound on the true ratio for that trace). Same search budget with and without refreshes.", "",
         "| policy | setting | worst ratio, no refreshes | worst ratio, ≤ 3 free refreshes |", "|---|---|---|---|"]
    for pol, s in itertools.product(("P7", "P5", "P9"), SETTINGS):
        w0 = max(r["ratio"] for r in res if r["policy"] == pol and r["setting"] == s and r["max_refreshes"] == 0)
        w3 = max(r["ratio"] for r in res if r["policy"] == pol and r["setting"] == s and r["max_refreshes"] == 3)
        L.append(f"| {pol} | {s} | {w0:.3f} | {w3:.3f} |")
    (out / "adversarial_study.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
