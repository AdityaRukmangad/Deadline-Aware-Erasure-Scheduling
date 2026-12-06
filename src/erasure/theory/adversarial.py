"""Adversarial trace search for the competitive-ratio question (spec C-1 fallback).

Random-restart hill climbing over small traces to maximise ALG_full / OPT_nocap (exact MILP, D11).
Because OPT_nocap <= OPT_true, the ratios found are upper bounds on the true ratio for those traces;
the search gives *empirical worst cases*, not a proof. No worst-case guarantee is claimed from it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from erasure.stream.engine import EngineParams, simulate
from erasure.stream.events import Request, Trace
from erasure.theory.offline import offline_optimum, online_full_cost
from erasure.utils.seeding import make_rng


@dataclass(frozen=True)
class AdversarialSetting:
    S: int
    delta: float
    rho: float
    rho_refresh: float
    c_a: float
    c_s: float
    h: float
    n_max: int = 10
    span: float = 10.0  # request times in [0, span]
    max_refreshes: int = 0


def _trace(times, shards, refreshes, st: AdversarialSetting) -> Trace:
    order = np.argsort(times, kind="stable")
    reqs = tuple(Request(i, float(times[j]), float(times[j]), int(shards[j]), st.delta) for i, j in enumerate(order))
    return Trace(reqs, tuple(sorted(float(r) for r in refreshes)), st.span, st.S)


def ratio_on(trace: Trace, make_policy: Callable, st: AdversarialSetting, make_estimators=None) -> float:
    opt = offline_optimum(trace, st.rho, st.rho_refresh, st.c_a, st.c_s, st.h)
    if not math.isfinite(opt.value) or opt.value <= 0:
        return math.nan
    run_until = st.span + st.delta + 2 * st.rho + st.rho_refresh + 1.0
    res = simulate(trace, make_policy(), EngineParams(st.rho, st.rho_refresh, st.c_a, st.c_s, run_until),
                   estimators=make_estimators() if make_estimators else None)
    return online_full_cost(res, st.h, opt.excluded) / opt.value


def adversarial_search(make_policy: Callable, st: AdversarialSetting, seed: int, restarts: int = 10,
                       steps: int = 200, make_estimators=None) -> dict:
    rng = make_rng(seed)
    best = {"ratio": -math.inf, "trace": None}
    for _ in range(restarts):
        n = int(rng.integers(1, st.n_max + 1))
        times = rng.uniform(0, st.span, n)
        shards = rng.integers(0, st.S, n)
        refreshes = list(rng.uniform(0, st.span + st.delta, int(rng.integers(0, st.max_refreshes + 1))))
        cur = ratio_on(_trace(times, shards, refreshes, st), make_policy, st, make_estimators)
        cur = -math.inf if math.isnan(cur) else cur
        for _ in range(steps):
            t2, s2, r2 = times.copy(), shards.copy(), list(refreshes)
            move = rng.integers(0, 5)
            if move == 0:
                i = rng.integers(0, len(t2)); t2[i] = np.clip(t2[i] + rng.normal(0, st.span / 10), 0, st.span)
            elif move == 1:
                s2[rng.integers(0, len(s2))] = rng.integers(0, st.S)
            elif move == 2 and len(t2) < st.n_max:
                t2 = np.append(t2, rng.uniform(0, st.span)); s2 = np.append(s2, rng.integers(0, st.S))
            elif move == 3 and len(t2) > 1:
                i = rng.integers(0, len(t2)); t2 = np.delete(t2, i); s2 = np.delete(s2, i)
            elif move == 4 and st.max_refreshes > 0:
                if r2 and rng.random() < 0.5:
                    r2.pop(int(rng.integers(0, len(r2))))
                elif len(r2) < st.max_refreshes:
                    r2.append(float(rng.uniform(0, st.span + st.delta)))
            val = ratio_on(_trace(t2, s2, r2, st), make_policy, st, make_estimators)
            if not math.isnan(val) and val >= cur:
                times, shards, refreshes, cur = t2, s2, r2, val
        if cur > best["ratio"]:
            tr = _trace(times, shards, refreshes, st)
            best = {"ratio": cur, "trace": tr}
    return best
