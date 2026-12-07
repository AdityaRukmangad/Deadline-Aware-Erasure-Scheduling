"""Exact average-cost MDP for small instances (item 3: evidence for a structural-optimality result).

Model (Poisson requests rate lam on S uniform shards, Poisson free refreshes rate mu, rho -> 0, capacity
ignored, single deadline cap T = Δ − 2ρ), discretised in time steps dt:
  state  E (empty) or (n, m, j): n pending, m distinct shards hit, oldest age j*dt (j = 0..J, J = round(T/dt))
  actions: wait (not allowed at j = J: the deadline guard) or retrain (cost c_a + c_s*m, system empties)
  per step while waiting: exposure cost h*n*dt; then with prob p_r a refresh clears everything for free,
  else with prob p_a one request arrives (new shard with prob (S − m)/S), else nothing.
Solved by relative value iteration; the long-run cost per day is g/dt. Exposure is linear in time, so the
oldest age matters only through the deadline, and the state is exact up to the time discretisation.
This is a numerical tool for Goat's theorem work, not a proof.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from erasure.theory.cost_model import CostParams


@dataclass(frozen=True)
class MDPSpec:
    p: CostParams
    T: float  # deadline cap (days); math.inf = no deadline (then J is set by T_horizon)
    mu: float  # refresh rate (per day)
    dt: float
    N: int  # cap on pending requests (arrivals at N are dropped; choose N well above lam*T)
    T_horizon: float | None = None  # age grid length when T is infinite

    @property
    def J(self) -> int:
        span = self.T if math.isfinite(self.T) else self.T_horizon
        return int(round(span / self.dt))


@dataclass
class MDPSolution:
    cost_rate: float  # per day
    act: np.ndarray  # bool [N+1, M+1, J+1]: True = retrain (only valid where m <= min(n, S), n >= 1)
    iters: int


def _probs(spec: MDPSpec) -> tuple[float, float]:
    """Per-step arrival and refresh probabilities lam*dt and mu*dt (exact expected rates; at most one event per
    step). Requires (lam + mu) * dt <= 1; the discretisation error is O(dt) and is removed by `extrapolated`."""
    pa, pr = spec.p.lam * spec.dt, spec.mu * spec.dt
    if pa + pr > 1:
        raise ValueError("dt too large: need (lam + mu) * dt <= 1")
    return pa, pr


def _valid(spec: MDPSpec) -> np.ndarray:
    S, N, J = spec.p.S, spec.N, spec.J
    M = min(N, S)
    n = np.arange(N + 1)[:, None, None]
    m = np.arange(M + 1)[None, :, None]
    ok = (n >= 1) & (m >= 1) & (m <= np.minimum(n, S))
    return np.broadcast_to(ok, (N + 1, M + 1, J + 1)).copy()


def _bellman(spec: MDPSpec, V: np.ndarray, VE: float, policy: np.ndarray | None):
    """One backup. V[n, m, j] for busy states, VE for the empty state. Returns (newV, newVE, act)."""
    p, S, N, J = spec.p, spec.p.S, spec.N, spec.J
    M = min(N, S)
    pa, pr = _probs(spec)
    pn = 1 - pa - pr
    dt = spec.dt
    n = np.arange(N + 1)[:, None, None].astype(float)
    m = np.arange(M + 1)[None, :, None].astype(float)
    # value after waiting one step from (n, m, j): next age j+1 (capped at J; waiting at J is disallowed anyway)
    Vj1 = np.concatenate([V[:, :, 1:], V[:, :, -1:]], axis=2)
    # arrival: n -> n+1 (capped), m -> m+1 with prob (S - m)/S
    Vn1_m1 = np.zeros_like(V)
    Vn1_m0 = np.zeros_like(V)
    Vn1_m0[:N] = Vj1[1:]
    Vn1_m0[N] = Vj1[N]
    Vn1_m1[:N, :M] = Vj1[1:, 1:]
    Vn1_m1[N, :M] = Vj1[N, :M]  # at the cap the arrival is dropped
    Vn1_m1[:, M] = Vn1_m0[:, M]
    q_new = (S - m) / S
    V_arr = q_new * Vn1_m1 + (1 - q_new) * Vn1_m0
    wait = p.h * n * dt + pr * VE + pa * V_arr + pn * Vj1
    # retrain now: pay, empty, then the empty state's step
    stepE = pa * V[1, 1, 0] + (1 - pa) * VE
    retrain = p.c_a + p.c_s * m + stepE
    wait = wait.copy()
    wait[:, :, J] = np.inf  # deadline guard
    if policy is None:
        act = retrain <= wait
    else:
        act = policy.copy()
        act[:, :, J] = True  # the deadline guard always retrains at the cap
    newV = np.where(act, retrain, wait)
    newVE = stepE
    return newV, newVE, act


def solve(spec: MDPSpec, policy: np.ndarray | None = None, tol: float = 1e-10, max_iter: int = 200_000) -> MDPSolution:
    """Relative value iteration (policy=None: optimal; else evaluate the given retrain mask)."""
    S, N, J = spec.p.S, spec.N, spec.J
    M = min(N, S)
    valid = _valid(spec)
    V = np.zeros((N + 1, M + 1, J + 1))
    VE = 0.0
    g = math.nan
    for it in range(1, max_iter + 1):
        newV, newVE, act = _bellman(spec, V, VE, policy)
        newV = np.where(valid, newV, 0.0)
        diff = np.concatenate([(newV - V)[valid], [newVE - VE]])
        lo, hi = diff.min(), diff.max()
        g = 0.5 * (lo + hi)
        V, VE = newV - newVE, 0.0  # relative to the empty state
        if hi - lo < tol:
            break
    return MDPSolution(cost_rate=g / spec.dt, act=act & valid, iters=it)


def threshold_policy(spec: MDPSpec, k: int) -> np.ndarray:
    """Retrain iff n >= k (the guard at j = J is enforced by the model)."""
    S, N, J = spec.p.S, spec.N, spec.J
    M = min(N, S)
    n = np.arange(N + 1)[:, None, None]
    return np.broadcast_to(n >= k, (N + 1, M + 1, J + 1)).copy()


def structure_report(spec: MDPSpec, act: np.ndarray) -> dict:
    """Is the optimal retrain region monotone (more pending / older => retrain) and threshold-shaped in n?"""
    valid = _valid(spec)
    S, N, J = spec.p.S, spec.N, spec.J
    M = min(N, S)
    viol_n = viol_j = viol_m = checks_n = checks_j = checks_m = 0
    thresholds = {}
    for m in range(1, M + 1):
        for j in range(J + 1):
            col = [act[n, m, j] for n in range(m, N + 1) if valid[n, m, j]]
            for a, b in zip(col, col[1:]):
                checks_n += 1
                viol_n += a and not b
            first = next((n for n in range(m, N + 1) if valid[n, m, j] and act[n, m, j]), None)
            thresholds[(m, j)] = first
    for n in range(1, N + 1):
        for m in range(1, min(n, S) + 1):
            for j in range(J):
                checks_j += 1
                viol_j += act[n, m, j] and not act[n, m, j + 1]
            for j in range(J + 1):
                if m + 1 <= min(n, S):
                    checks_m += 1
                    viol_m += (not act[n, m, j]) and act[n, m + 1, j]  # more shards should not make retraining *more* attractive
    ks = [k for k in thresholds.values() if k is not None]
    return {"monotone_in_n_violations": int(viol_n), "checks_n": int(checks_n),
            "monotone_in_age_violations": int(viol_j), "checks_age": int(checks_j),
            "more_shards_triggers_retrain": int(viol_m), "checks_m": int(checks_m),
            "threshold_k_min": int(min(ks)) if ks else None, "threshold_k_max": int(max(ks)) if ks else None}


def extrapolated(p: CostParams, T: float, mu: float, steps: int, N: int, policy_fn=None) -> tuple[float, float, float]:
    """Richardson extrapolation over dt = T/steps and T/(2*steps): returns (coarse, fine, 2*fine - coarse).
    policy_fn(spec) -> retrain mask, or None for the optimal policy."""
    vals = []
    for st in (steps, 2 * steps):
        spec = MDPSpec(p, T, mu, dt=T / st, N=N)
        vals.append(solve(spec, None if policy_fn is None else policy_fn(spec)).cost_rate)
    return vals[0], vals[1], 2 * vals[1] - vals[0]
