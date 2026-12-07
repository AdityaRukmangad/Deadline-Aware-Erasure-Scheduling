"""Phase 4 analysis: hypothesis tests (H1-H5), objective checks (O2-O7), tables and figures.

python -m erasure.experiments.analyze --core <dir> --sens <dir> --pareto <dir> --robust <dir> --out paper

Inputs are grid run directories (each with grid_metrics.csv). Outputs: <out>/tables/*.md, <out>/figures/*.{pdf,png},
<out>/tables/hypotheses.json. All comparisons are paired by seed within a cell; Holm correction within each family.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from erasure.experiments.stats import bootstrap_ci, holm, paired_compare
from erasure.theory.cost_model import CostParams
from erasure.theory.renewal import renewal_curve, renewal_k_star
from erasure.viz.style import POLICY_STYLE, apply_rc, style

P0, P1, P2, P3, P5, P7, P8, P9 = ("P0-immediate", "P1-periodic", "P2-size-threshold", "P3-lazy-deadline",
                                  "P5-proposed-A", "P7-greedy-D", "P8-best-fixed-k", "P9-MLA-OnlTree")
CELL_KEYS = ("cell_lam_delta", "cell_arrival", "cell_refresh_per_delta", "cell_c_a", "cell_S", "cell_delta",
             "cell_targets", "cell_tiers", "cell_rho_frac", "cell_h", "cell_lam_bias")


def load(run_dir: str | Path) -> list[dict]:
    with open(Path(run_dir) / "grid_metrics.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def by_cell(rows: list[dict]) -> dict[tuple, dict[str, dict[str, dict]]]:
    """cell -> policy -> seed -> row"""
    out: dict = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        out[tuple(r.get(k, "") for k in CELL_KEYS)][r["policy"]][r["seed"]] = r
    return out


def _f(x) -> float:
    return float("nan") if x in (None, "") else float(x)


def vec(cell: dict, pol: str, metric: str, seeds: list[str]) -> np.ndarray:
    """Per-seed values; empty cells (metric not computed in this cell, e.g. M7) become NaN."""
    return np.array([_f(cell[pol][s].get(metric)) for s in seeds])


def cell_label(key: tuple) -> dict:
    return dict(zip([k.replace("cell_", "") for k in CELL_KEYS], key))


def fnum(x: float, d: int = 2) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


# ---------------------------------------------------------------- core analysis

def analyze_core(rows: list[dict], tables: Path) -> dict:
    cells = by_cell(rows)
    fam: dict[str, list] = defaultdict(list)  # comparison family -> [(cell key, PairedResult)]
    table = []
    for key, c in sorted(cells.items(), key=lambda kv: (float(kv[0][0]), kv[0][1], float(kv[0][2]), float(kv[0][3]))):
        seeds = sorted(c[P5])
        cr = {p: vec(c, p, "cost_rate", seeds) for p in c}
        best_tuned = np.minimum(cr[P1], cr[P2])
        comps = {
            "H1_M1_vs_P0": paired_compare(vec(c, P5, "M1_compute", seeds), vec(c, P0, "M1_compute", seeds), "less"),
            "cost_vs_P0": paired_compare(cr[P5], cr[P0], "less"),
            "cost_vs_best_tuned_P1P2": paired_compare(cr[P5], best_tuned, "two-sided"),
            "cost_vs_P7": paired_compare(cr[P5], cr[P7], "two-sided"),
            "cost_vs_P9": paired_compare(cr[P5], cr[P9], "two-sided"),
            "cost_vs_P8": paired_compare(cr[P5], cr[P8], "two-sided"),
        }
        for name, res in comps.items():
            fam[name].append((key, res))
        viol = {p: float(np.mean(vec(c, p, "M3_sla_violation_rate", seeds))) for p in c}
        m7 = {p: float(np.nanmean(v)) for p in c if not np.all(np.isnan(v := vec(c, p, "M7_ratio", seeds)))}
        table.append({"key": key, "cr": {p: float(v.mean()) for p, v in cr.items()}, "viol": viol, "m7": m7,
                      "comps": comps, "n": len(seeds)})
    # Holm within each family
    for name, lst in fam.items():
        adj = holm([r.p_value for _, r in lst])
        for (key, r), pa in zip(lst, adj):
            object.__setattr__(r, "p_holm", pa)

    lines = ["# Core grid: cost per day (mean over 30 seeds) and P5 comparisons", "",
             "Δ = 7 d, S = 20, c_s = 1, h = 0.5. Relative difference = mean over seeds of P5/X − 1 with 95% bootstrap CI; "
             "p = paired Wilcoxon, Holm-adjusted within each comparison family (81 cells). ✓ = significant at 0.05.", "",
             "| λΔ | arrivals | refresh/Δ | c_a | P0 | P1t | P2t | P3 | **P5** | P7 | P9 | P8 | P5 vs P0 | P5 vs best tuned P1/P2 | P5 vs P7 | P5 vs P8 |",
             "|" + "---|" * 16]

    def rel(res) -> str:
        sig = "✓" if res.p_holm < 0.05 else ""
        return f"{100 * res.mean_rel_diff:+.1f}% [{100 * res.ci_low:+.1f}, {100 * res.ci_high:+.1f}]{sig}"

    for t in table:
        k, cr, cp = t["key"], t["cr"], t["comps"]
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | " + " | ".join(fnum(cr[p]) for p in (P0, P1, P2, P3, P5, P7, P9, P8))
                     + f" | {rel(cp['cost_vs_P0'])} | {rel(cp['cost_vs_best_tuned_P1P2'])} | {rel(cp['cost_vs_P7'])} | {rel(cp['cost_vs_P8'])} |")
    (tables / "core_costs.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Hypotheses on the core grid
    h1 = [(k, r) for k, r in fam["H1_M1_vs_P0"]]
    h1_cells = [{"cell": cell_label(k), "M1_rel": r.mean_rel_diff, "ci": [r.ci_low, r.ci_high], "p_holm": r.p_holm,
                 "pass": r.mean_rel_diff <= -0.30 and r.p_holm < 0.05} for k, r in h1]
    guarded = (P3, P5, P7, P8, P9)
    max_viol_guarded = max(v for t in table for p, v in t["viol"].items() if p in guarded)
    h5 = defaultdict(list)
    for t in table:
        for p in (P1, P2, P5):
            h5[(p, t["key"][1])].append(t["viol"][p])
    m7_p5 = [t["m7"].get(P5) for t in table if P5 in t["m7"] and not math.isnan(t["m7"][P5])]

    def frac(name: str, cond) -> dict:
        lst = fam[name]
        return {"n_cells": len(lst), "n_sig_better": sum(1 for _, r in lst if r.p_holm < 0.05 and r.mean_rel_diff < 0),
                "n_sig_worse": sum(1 for _, r in lst if r.p_holm < 0.05 and r.mean_rel_diff > 0),
                "n_meeting_target": sum(1 for _, r in lst if cond(r)),
                "median_rel": float(np.median([r.mean_rel_diff for _, r in lst])),
                "min_rel": float(min(r.mean_rel_diff for _, r in lst)), "max_rel": float(max(r.mean_rel_diff for _, r in lst))}

    return {
        "H1": {"statement": "P5 cuts M1 (erasure compute) by >= 30% vs P0 at zero violations (Holm, paired Wilcoxon)",
               "cells_pass": sum(c["pass"] for c in h1_cells), "cells": len(h1_cells),
               "by_c_a": {ca: f"{sum(c['pass'] for c in h1_cells if c['cell']['c_a'] == ca)}/{sum(1 for c in h1_cells if c['cell']['c_a'] == ca)}"
                          for ca in sorted({c['cell']['c_a'] for c in h1_cells}, key=float)}},
        "O2_max_violation_guarded": max_viol_guarded,
        "O3_vs_P0": frac("cost_vs_P0", lambda r: r.mean_rel_diff <= -0.30),
        "O3_vs_best_tuned_P1P2": frac("cost_vs_best_tuned_P1P2", lambda r: r.mean_rel_diff <= -0.15),
        "vs_P7": frac("cost_vs_P7", lambda r: r.mean_rel_diff <= 0),
        "vs_P9": frac("cost_vs_P9", lambda r: r.mean_rel_diff <= 0),
        "vs_P8_oracle": frac("cost_vs_P8", lambda r: abs(r.mean_rel_diff) <= 0.05),
        "H4_O5_M7_P5": {"cells": len(m7_p5), "mean": float(np.mean(m7_p5)) if m7_p5 else None,
                        "max_cell_mean": float(np.max(m7_p5)) if m7_p5 else None},
        "H5_violation_by_arrival": {f"{p}|{a}": float(np.mean(v)) for (p, a), v in sorted(h5.items())},
    }


def analyze_h3(rows: list[dict]) -> dict:
    """H3: renewal-optimal k* (true λ, μ, T) vs P8's hindsight k, Poisson cells."""
    cells = by_cell(rows)
    out = []
    for key, c in cells.items():
        lab = cell_label(key)
        if lab["arrival"] != "poisson" or P8 not in c:
            continue
        seeds = sorted(c[P8])
        d, ld = float(lab["delta"]), float(lab["lam_delta"])
        p = CostParams(S=int(float(lab["S"])), lam=ld / d, h=0.5, c_a=float(lab["c_a"]), c_s=1.0)
        k_star = renewal_k_star(d - 2 * 0.02 * d, float(lab["refresh_per_delta"]) / d, p)
        k8 = float(np.median(vec(c, P8, "P8_k", seeds)))
        out.append({"cell": lab, "k_star": k_star, "P8_k_median": k8, "rel": k_star / k8 - 1})
    return {"statement": "analytic k* within 15% of simulation-optimal (P8 hindsight) k, Poisson",
            "n": len(out), "n_within_15pct": sum(abs(o["rel"]) <= 0.15 for o in out), "cells": out,
            "note": "P8 searches a geometric k grid (16 values), so its k has grid resolution."}


def analyze_ablation(rows: list[dict]) -> dict:
    """O4/H2 + ablations in cells with frequent refreshes (2 per Δ)."""
    cells = by_cell(rows)
    res = defaultdict(list)
    for key, c in cells.items():
        lab = cell_label(key)
        if float(lab["refresh_per_delta"]) < 1:
            continue
        seeds = sorted(c[P5])
        for name in ("P5-static-k", "P5-count", "P6-proposed-B"):
            if name not in c:
                continue
            res[name].append({
                "cell": lab,
                "piggy_P5": float(vec(c, P5, "M6_piggyback_rate", seeds).mean()),
                "piggy_other": float(vec(c, name, "M6_piggyback_rate", seeds).mean()),
                "erasure_retrains_rel": float(np.mean(vec(c, P5, "M5_erasure_retrains", seeds) /
                                                      np.maximum(vec(c, name, "M5_erasure_retrains", seeds), 1e-9)) - 1),
                "cost_rel": float(np.mean(vec(c, P5, "cost_rate", seeds) / vec(c, name, "cost_rate", seeds)) - 1),
            })
    summ = {}
    for name, lst in res.items():
        summ[name] = {"cells": len(lst), "mean_piggy_P5": float(np.mean([x["piggy_P5"] for x in lst])),
                      "mean_piggy_other": float(np.mean([x["piggy_other"] for x in lst])),
                      "median_erasure_retrains_rel": float(np.median([x["erasure_retrains_rel"] for x in lst])),
                      "median_cost_rel": float(np.median([x["cost_rel"] for x in lst]))}
    return summ


def analyze_sensitivity(rows: list[dict], tables: Path) -> None:
    cells = by_cell(rows)
    lines = ["# One-at-a-time sensitivity (base: λΔ 50, mmpp5, 0.3 refresh/Δ, c_a/c_s 5, S 20, Δ 7 d)", "",
             "| varied | P0 | P1t | P2t | P3 | **P5** | P7 | P9 | P8 | P5 vs best tuned | P5 vs P7 | max violations (guarded) | M7 P5 |",
             "|" + "---|" * 13]
    base = {"S": "20", "delta": "7.0", "targets": "uniform", "tiers": "single", "rho_frac": "0.02"}
    for key, c in cells.items():
        lab = cell_label(key)
        varied = ", ".join(f"{k}={lab[k]}" for k in base if str(lab[k]) != base[k]) or "base"
        seeds = sorted(c[P5])
        cr = {p: vec(c, p, "cost_rate", seeds) for p in c}
        bt = paired_compare(cr[P5], np.minimum(cr[P1], cr[P2]))
        p7 = paired_compare(cr[P5], cr[P7])
        mv = max(float(vec(c, p, "M3_sla_violation_rate", seeds).mean()) for p in (P3, P5, P7, P8, P9))
        v7 = vec(c, P5, "M7_ratio", seeds)
        m7 = float(np.nanmean(v7)) if not np.all(np.isnan(v7)) else math.nan
        lines.append(f"| {varied} | " + " | ".join(fnum(cr[p].mean()) for p in (P0, P1, P2, P3, P5, P7, P9, P8))
                     + f" | {100 * bt.mean_rel_diff:+.1f}% | {100 * p7.mean_rel_diff:+.1f}% | {mv:.3f} | {fnum(m7, 3)} |")
    (tables / "sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_robustness(rows: list[dict]) -> dict:
    """M12/O7: P5 cost at λ̂ bias b relative to bias 1 (same cell otherwise, paired by seed)."""
    cells = by_cell(rows)
    groups = defaultdict(dict)
    for key, c in cells.items():
        lab = cell_label(key)
        groups[(lab["lam_delta"], lab["arrival"])][float(lab["lam_bias"])] = c
    out = {}
    for g, bias_cells in groups.items():
        ref = bias_cells[1.0]
        seeds = sorted(ref[P5])
        r1 = vec(ref, P5, "cost_rate", seeds)
        out["|".join(g)] = {str(b): float(np.mean(vec(bc, P5, "cost_rate", seeds) / r1) - 1) for b, bc in sorted(bias_cells.items())}
    worst = max(abs(v) for d in out.values() for v in d.values())
    return {"statement": "P5 cost degradation under ±50% λ̂ error <= 10% (O7)", "by_group": out, "worst_abs": worst}


def analyze_tiers(rows: list[dict], tables: Path) -> dict:
    """D23: single vs two deadline tiers; P5 vs best tuned P1/P2, practice baselines and P7 (30 seeds)."""
    cells = by_cell(rows)
    lines = ["# Deadline tiers as a factor (D23): cost per day, 30 seeds", "",
             "Two tiers: 30% of requests with Δ/7, 70% with Δ (Δ = 7 d). refresh 0.3/Δ, c_a/c_s = 5, S = 20. "
             "Relative = mean over seeds of P5/X − 1 [95% bootstrap CI]; ✓ = Holm-adjusted Wilcoxon p < 0.05 (18 cells).", "",
             "| tiers | λΔ | arrivals | P5 | best tuned P1/P2 | P1-fixed | P2-fixed | P7 | P5 vs best tuned | P5 vs P7 | P2-fixed violations |",
             "|" + "---|" * 11]
    recs, pv_bt, pv_p7 = [], [], []
    for key, c in sorted(cells.items(), key=lambda kv: (kv[0][CELL_KEYS.index("cell_tiers")], float(kv[0][0]), kv[0][1])):
        seeds = sorted(c[P5])
        cr = {p: vec(c, p, "cost_rate", seeds) for p in c}
        bt = np.minimum(cr[P1], cr[P2])
        r_bt, r_p7 = paired_compare(cr[P5], bt), paired_compare(cr[P5], cr[P7])
        recs.append((key, cr, bt, r_bt, r_p7, float(vec(c, "P2-fixed", "M3_sla_violation_rate", seeds).mean())))
        pv_bt.append(r_bt.p_value); pv_p7.append(r_p7.p_value)
    for (key, cr, bt, r_bt, r_p7, v2), a1, a2 in zip(recs, holm(pv_bt), holm(pv_p7)):
        f = lambda r, p: f"{100 * r.mean_rel_diff:+.1f}% [{100 * r.ci_low:+.1f}, {100 * r.ci_high:+.1f}]{'✓' if p < 0.05 else ''}"  # noqa: E731
        lines.append(f"| {key[CELL_KEYS.index('cell_tiers')]} | {key[0]} | {key[1]} | {cr[P5].mean():.2f} | {bt.mean():.2f} | "
                     f"{cr['P1-fixed'].mean():.2f} | {cr['P2-fixed'].mean():.2f} | {cr[P7].mean():.2f} | {f(r_bt, a1)} | {f(r_p7, a2)} | {v2:.4f} |")
    (tables / "tiers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = {}
    for tier in ("single", "two"):
        sel = [r for r in recs if r[0][CELL_KEYS.index("cell_tiers")] == tier]
        out[tier] = {"median_vs_best_tuned": float(np.median([r[3].mean_rel_diff for r in sel])),
                     "min_vs_best_tuned": float(min(r[3].mean_rel_diff for r in sel)),
                     "median_vs_P7": float(np.median([r[4].mean_rel_diff for r in sel]))}
    return out


def analyze_practice(rows: list[dict]) -> dict:
    """H5 with untuned practice baselines: violation rate by arrival regime; P5 cost vs practice."""
    cells = by_cell(rows)
    viol = defaultdict(list)
    rel = defaultdict(list)
    for key, c in cells.items():
        seeds = sorted(c[P5])
        for p in ("P1-fixed", "P2-fixed", P5):
            viol[(p, key[1])].append(float(vec(c, p, "M3_sla_violation_rate", seeds).mean()))
        for p in ("P1-fixed", "P2-fixed"):
            rel[p].append(float(np.mean(vec(c, P5, "cost_rate", seeds) / vec(c, p, "cost_rate", seeds)) - 1))
    return {"violation_rate_mean_by_arrival": {f"{p}|{a}": float(np.mean(v)) for (p, a), v in sorted(viol.items())},
            "violation_rate_max_by_arrival": {f"{p}|{a}": float(np.max(v)) for (p, a), v in sorted(viol.items())},
            "P5_cost_vs_practice_median": {p: float(np.median(v)) for p, v in rel.items()},
            "P5_cost_vs_practice_min": {p: float(np.min(v)) for p, v in rel.items()}}


# ---------------------------------------------------------------- figures

def _clean_log_axis(axis, ticks=None) -> None:
    """Log axis with plain major labels only (no minor-tick clutter)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    if ticks is not None:
        axis.set_ticks(ticks)
    else:
        axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def fig_gk(figs: Path) -> None:
    import matplotlib.pyplot as plt

    p = CostParams(S=20, lam=2.0, h=0.5, c_a=5.0, c_s=1.0)
    K = 40
    k = np.arange(1, K + 1)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    curves = [(math.inf, 0.0, "g(k): no cap, no refresh", "#257de0", "-"),
              (6.72, 0.0, "deadline cap Δ−2ρ = 6.72 d", "#f47230", "--"),
              (6.72, 0.3, "cap + refresh μ = 0.3/d", "#00b894", ":")]
    for T, mu, lab, col, ls in curves:
        y = renewal_curve(K, T, mu, p)
        ax.plot(k, y, ls, color=col, label=lab)
        ks = int(np.argmin(y)) + 1
        ax.plot([ks], [y[ks - 1]], "o", color=col, markeredgecolor="white", markeredgewidth=1)
        ax.annotate(f"k*={ks}", (ks, y[ks - 1]), textcoords="offset points", xytext=(4, -10), fontsize=7, color="#191919")
    ax.axvspan(1 + 2.0 * 6.72, K, color="#e6e6e6", alpha=0.5, lw=0)
    ax.text(K - 1, 0.4, "cap binds (k > 1 + λT)", ha="right", va="bottom", fontsize=7, color="#666666")
    ax.set_xlabel("batch threshold k")
    ax.set_ylabel("cost per day")
    ax.set_ylim(0, 12.5)
    ax.legend(loc="upper center", fontsize=7)
    fig.savefig(figs / "gk_curve.pdf"); fig.savefig(figs / "gk_curve.png"); plt.close(fig)


def _rel_to_oracle(c: dict, pol: str) -> tuple[float, float, float]:
    seeds = sorted(c[P8])
    x = vec(c, pol, "cost_rate", seeds) / vec(c, P8, "cost_rate", seeds)
    lo, hi = bootstrap_ci(x)
    return float(x.mean()), lo, hi


def fig_cost_vs_load(core_rows: list[dict], figs: Path) -> None:
    import matplotlib.pyplot as plt

    cells = by_cell(core_rows)
    arrivals = ("poisson", "mmpp5", "mmpp20")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    pols = (P5, P7, P9, P2, P1, P3)
    for ax, arr in zip(axes, arrivals):
        for pol in pols:
            xs, ys, lo, hi = [], [], [], []
            for ld in (5, 50, 500):
                key = next((k for k in cells if float(k[0]) == ld and k[1] == arr and float(k[2]) == 0.3 and float(k[3]) == 5.0), None)
                if key is None:
                    continue
                m, a, b = _rel_to_oracle(cells[key], pol)
                xs.append(ld); ys.append(m); lo.append(m - a); hi.append(b - m)
            lab, col, mk = style(pol)
            ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker=mk, label=lab, capsize=2, lw=1.5)
        ax.set_xscale("log"); ax.set_title(f"arrivals: {arr}"); ax.set_xlabel("λΔ (requests per deadline)")
        _clean_log_axis(ax.xaxis, [5, 50, 500])
        ax.axhline(1.0, color="#666666", lw=0.8)
    axes[0].set_ylabel("cost / P8 oracle cost")
    axes[0].set_ylim(0.8, 1.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.08))
    fig.savefig(figs / "cost_vs_load.pdf"); fig.savefig(figs / "cost_vs_load.png"); plt.close(fig)


def fig_pareto(pareto_rows: list[dict], figs: Path) -> None:
    import matplotlib.pyplot as plt

    cells = by_cell(pareto_rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=False)
    for ax, arr in zip(axes, ("poisson", "mmpp20")):
        for pol in (P5, P7, P9, P8, P2, P1, P3, P0):
            pts = []
            for key, c in cells.items():
                if key[1] != arr:
                    continue
                seeds = sorted(c[pol])
                pts.append((float(key[CELL_KEYS.index("cell_h")]), vec(c, pol, "M4_exposure_integral", seeds).mean(),
                            vec(c, pol, "M1_compute", seeds).mean()))
            pts.sort()
            lab, col, mk = style(pol)
            ax.plot([p[1] for p in pts], [p[2] for p in pts], marker=mk, color=col, label=lab, lw=1.2)
        ax.set_xscale("log"); ax.set_yscale("log")
        _clean_log_axis(ax.xaxis); _clean_log_axis(ax.yaxis)
        ax.set_xlabel("exposure integral (request-days)"); ax.set_ylabel("erasure compute (cost units)")
        ax.set_title(f"{arr}: each point is one h ∈ {{0.05 … 5}}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=8, bbox_to_anchor=(0.5, 1.06))
    fig.savefig(figs / "pareto_h.pdf"); fig.savefig(figs / "pareto_h.png"); plt.close(fig)


def fig_piggyback(core_rows: list[dict], figs: Path) -> None:
    import matplotlib.pyplot as plt

    cells = by_cell(core_rows)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for pol in (P5, "P5-static-k", P7, P3):
        xs, ys = [], []
        for r in (0.0, 0.3, 2.0):
            vals = [float(np.mean(vec(c, pol, "M6_piggyback_rate", sorted(c[pol]))))
                    for k, c in cells.items() if float(k[2]) == r and float(k[0]) == 50 and float(k[3]) == 5.0 and pol in c]
            xs.append(r); ys.append(np.mean(vals))
        lab, col, mk = style(pol)
        ls = "--" if pol == "P5-static-k" else "-"
        ax.plot(xs, ys, ls, marker=mk, color=col, label=lab, markerfacecolor="white" if pol == "P5-static-k" else col)
    ax.set_xlabel("drift refreshes per deadline window Δ"); ax.set_ylabel("share of requests piggybacked")
    ax.legend(fontsize=7)
    fig.savefig(figs / "piggyback.pdf"); fig.savefig(figs / "piggyback.png"); plt.close(fig)


def fig_m7(core_rows: list[dict], figs: Path) -> None:
    import matplotlib.pyplot as plt

    pols = (P5, P7, P9, P8, P2, P1, P3)
    data = {p: [_f(r.get("M7_ratio")) for r in core_rows if r["policy"] == p] for p in pols}
    data = {p: [x for x in v if not math.isnan(x)] for p, v in data.items()}
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    bp = ax.boxplot([data[p] for p in pols], showfliers=False, widths=0.6, patch_artist=True)
    for patch, p in zip(bp["boxes"], pols):
        patch.set_facecolor(style(p)[1]); patch.set_alpha(0.35); patch.set_edgecolor(style(p)[1])
    for med in bp["medians"]:
        med.set_color("#191919")
    ax.set_xticks(range(1, len(pols) + 1), ["P5", "P7", "P9", "P8", "P2t", "P1t", "P3"], fontsize=8)
    ax.axhline(1.2, color="#666666", lw=0.8, ls="--"); ax.text(len(pols) + 0.4, 1.2, "1.2", va="center", fontsize=7, color="#666666")
    ax.set_ylabel("cost / P* (λΔ ≤ 50 cells)")
    fig.savefig(figs / "m7.pdf"); fig.savefig(figs / "m7.png"); plt.close(fig)


def fig_robustness(rob_rows: list[dict], figs: Path) -> None:
    import matplotlib.pyplot as plt

    cells = by_cell(rob_rows)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    groups = sorted({(k[0], k[1]) for k in cells})
    colors = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
    markers = ["o", "s", "^", "D"]
    for (ld, arr), col, mk in zip(groups, colors, markers):
        ref = next(c for k, c in cells.items() if (k[0], k[1]) == (ld, arr) and float(k[CELL_KEYS.index("cell_lam_bias")]) == 1.0)
        seeds = sorted(ref[P5])
        r1 = vec(ref, P5, "cost_rate", seeds)
        pts = sorted((float(k[CELL_KEYS.index("cell_lam_bias")]), float(np.mean(vec(c, P5, "cost_rate", seeds) / r1)) - 1)
                     for k, c in cells.items() if (k[0], k[1]) == (ld, arr))
        ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], marker=mk, color=col, label=f"λΔ {ld}, {arr}")
    ax.axhspan(-10, 10, color="#e6e6e6", alpha=0.5, lw=0)
    ax.set_xlabel(r"$\hat{\lambda}/\lambda$ (estimation bias)"); ax.set_ylabel("P5 cost change vs unbiased (%)")
    ax.legend(fontsize=7)
    fig.savefig(figs / "robustness.pdf"); fig.savefig(figs / "robustness.png"); plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--core", required=True)
    ap.add_argument("--sens")
    ap.add_argument("--pareto")
    ap.add_argument("--robust")
    ap.add_argument("--tiers")
    ap.add_argument("--practice")
    ap.add_argument("--out", default="paper")
    a = ap.parse_args(argv)
    out = Path(a.out)
    tables, figs = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    apply_rc()
    core = load(a.core)
    results = {"core": analyze_core(core, tables), "H3": analyze_h3(core), "O4_ablation": analyze_ablation(core),
               "sources": {"core": a.core, "sens": a.sens, "pareto": a.pareto, "robust": a.robust}}
    fig_gk(figs); fig_cost_vs_load(core, figs); fig_piggyback(core, figs); fig_m7(core, figs)
    if a.sens:
        analyze_sensitivity(load(a.sens), tables)
    if a.pareto:
        fig_pareto(load(a.pareto), figs)
    if a.robust:
        rob = load(a.robust)
        results["M12_O7"] = analyze_robustness(rob)
        fig_robustness(rob, figs)
    if a.tiers:
        results["tiers"] = analyze_tiers(load(a.tiers), tables)
    if a.practice:
        results["H5_practice"] = analyze_practice(load(a.practice))
    results["sources"].update({"tiers": a.tiers, "practice": a.practice})
    (tables / "hypotheses.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "H3"}, indent=1, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
