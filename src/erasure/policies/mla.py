"""P9: online Multi-Level Aggregation algorithm of Bienkowski et al. (ESA 2016), depth-2 case (D12).

Our instance as an MLAP tree: root r -> quasi-root q (weight c_a, the retrain setup) -> one leaf per shard
(weight c_s). A request on shard v waits at leaf v with waiting cost h * (t - t_event) and a hard deadline.

Algorithm OnlTree (paper section 4.2), depth 2:
- Maturity. A subtree Z rooted at q is mature at tau if its pending waiting cost >= its weight. For depth 2
  the best Z at time tau contains exactly the leaves with h*W_v(tau) >= c_s, W_v(tau) = sum over pending
  requests at v of (tau - t_event); so the maturity time of q is the earliest tau with
      sum_v max(0, h*W_v(tau) - c_s) >= c_a,
  and the critical tree C is q plus those leaves.
- Service at q's maturity time: C plus E = Urgent(other leaves, c_a, leaf maturity): leaves in order of
  increasing maturity time (earliest tau with h*W_v(tau) >= c_s) until their weight reaches c_a.
Adaptations, stated explicitly (not in the paper):
- Deadlines (paper's waiting costs are continuous): at the D1 guard time we serve as in the paper's OnlTreeD
  (section 3.3), depth 2: q plus the leaves with earliest pending deadlines until their weight reaches c_a.
- The paper's reduction to L-decreasing trees (Theorem 2.1) is not applied; the tree is used as is.
  So the paper's competitive guarantee is not claimed for this implementation. [VERIFY L in full version]
- Leaves without pending requests are never added (they have infinite maturity time / deadline).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from erasure.policies.base import DEADLINE_GUARD, MATURITY, NOOP, Decision, EventKind, StateView


def _urgent(order: list[tuple[float, int]], beta: float, weight: float) -> list[int]:
    """Smallest prefix (by urgency) whose total weight reaches beta (or all of them); at least one node."""
    out, w = [], 0.0
    for _, v in sorted(order):
        if out and w >= beta:
            break
        out.append(v)
        w += weight
    return out


def quasi_root_maturity(stats: dict[int, tuple[int, float, float]], h: float, c_a: float, c_s: float) -> float:
    """Earliest tau with sum_v max(0, h*(n_v*tau - A_v) - c_s) >= c_a. Piecewise-linear, non-decreasing."""
    if h <= 0 or not stats:
        return math.inf
    # leaf v contributes from its own maturity time tau_v = (c_s/h + A_v) / n_v onward, with slope h*n_v
    leaves = sorted(((c_s / h + A) / n, n, A) for n, A, _ in stats.values())
    slope, intercept = 0.0, 0.0  # sum over active leaves of h*n*tau - (h*A + c_s)
    for i, (tau_v, n, A) in enumerate(leaves):
        slope += h * n
        intercept += h * A + c_s
        tau = (c_a + intercept) / slope  # solves slope*tau - intercept = c_a with current active set
        nxt = leaves[i + 1][0] if i + 1 < len(leaves) else math.inf
        if tau <= nxt:
            return max(tau, tau_v)
    return math.inf


@dataclass(frozen=True)
class MLAOnlTree:
    h: float
    c_a: float
    c_s: float
    name: str = "P9-MLA-OnlTree"

    def decide(self, kind: EventKind, view: StateView) -> Decision:
        if len(view.pending) == 0:
            return NOOP
        stats = view.pending.shard_stats()
        g = view.guard_time()
        if view.now >= g - 1e-12:  # deadline: OnlTreeD service (earliest deadlines, weight up to c_a)
            leaves = _urgent([(d, v) for v, (_, _, d) in stats.items()], self.c_a, self.c_s)
            return Decision(retrain=True, shards=frozenset(leaves), reason=DEADLINE_GUARD)
        M = quasi_root_maturity(stats, self.h, self.c_a, self.c_s)
        if view.now >= M - 1e-9:
            crit = {v for v, (n, A, _) in stats.items() if self.h * (n * view.now - A) >= self.c_s - 1e-12}
            rest = [((self.c_s / self.h + A) / n, v) for v, (n, A, _) in stats.items() if v not in crit]
            extra = _urgent(rest, self.c_a, self.c_s)
            return Decision(retrain=True, shards=frozenset(crit | set(extra)), reason=MATURITY)
        return Decision(wake_at=min(M, g))
