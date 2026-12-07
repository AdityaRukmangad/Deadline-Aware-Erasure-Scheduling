"""Generate paper/generated/*.tex from result files, so no number in the paper is transcribed by hand.

python -m erasure.viz.paper_numbers --hyp paper/tables/hypotheses.json --real results_archive/real/summary.json \
       --m11 results_archive/m11/throughput.json --out paper/generated
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def pct(x: float, signed: bool = True, d: int = 1) -> str:
    return f"{100 * x:+.{d}f}" if signed else f"{100 * x:.{d}f}"


def names_ds(d: str) -> str:
    return {"adult": "Adult", "acsincome": "ACSIncome", "covertype": "Covertype"}.get(d, d)


def macros(h: dict, real: list[dict], m11: dict, n: dict) -> dict[str, str]:
    c = h["core"]
    t = h.get("tiers", {})
    pr = h.get("H5_practice", {})
    ab = h["O4_ablation"]
    hfive = pr.get("violation_rate_max_by_arrival", {})
    p2max = max((v for k, v in hfive.items() if k.startswith("P2-fixed")), default=float("nan"))
    m = {
        "RcoreCells": str(c["O3_vs_P0"]["n_cells"]), "RcoreSeeds": str(n["core_seeds"]), "RotherSeeds": str(n["other_seeds"]),
        "RtuneSeeds": str(n["tune_seeds"]), "RlamWindow": str(n["lam_window"]),
        "RhonePass": str(c["H1"]["cells_pass"]), "RhoneCells": str(c["H1"]["cells"]),
        "RhoneLow": c["H1"]["by_c_a"]["0.5"], "RhoneMid": c["H1"]["by_c_a"]["5.0"], "RhoneHigh": c["H1"]["by_c_a"]["50.0"],
        "RbtMedian": pct(c["O3_vs_best_tuned_P1P2"]["median_rel"]), "RbtBetter": str(c["O3_vs_best_tuned_P1P2"]["n_sig_better"]),
        "RbtWorse": str(c["O3_vs_best_tuned_P1P2"]["n_sig_worse"]), "RbtMeet": str(c["O3_vs_best_tuned_P1P2"]["n_meeting_target"]),
        "RpeightMedian": pct(c["vs_P8_oracle"]["median_rel"]), "RpeightBetter": str(c["vs_P8_oracle"]["n_sig_better"]),
        "RpeightWorse": str(c["vs_P8_oracle"]["n_sig_worse"]),
        "RpsevenMedian": pct(c["vs_P7"]["median_rel"]), "RpsevenBetter": str(c["vs_P7"]["n_sig_better"]), "RpsevenWorse": str(c["vs_P7"]["n_sig_worse"]),
        "RpnineMedian": pct(c["vs_P9"]["median_rel"]), "RpnineBetter": str(c["vs_P9"]["n_sig_better"]), "RpnineWorse": str(c["vs_P9"]["n_sig_worse"]),
        "RmsevenMean": f"{c['H4_O5_M7_P5']['mean']:.2f}", "RmsevenMax": f"{c['H4_O5_M7_P5']['max_cell_mean']:.2f}",
        "RmsevenCells": str(c["H4_O5_M7_P5"]["cells"]),
        "RhthreePass": str(h["H3"]["n_within_15pct"]), "RhthreeN": str(h["H3"]["n"]),
        "RmtwelveWorst": pct(h["M12_O7"]["worst_abs"], signed=False),
        "RpiggyP": pct(ab["P5-static-k"]["mean_piggy_P5"], signed=False, d=0),
        "RpiggyStatic": pct(ab["P5-static-k"]["mean_piggy_other"], signed=False, d=0),
        "RretrainRed": pct(-ab["P5-static-k"]["median_erasure_retrains_rel"], signed=False, d=0),
        "RpsixRetrain": pct(-ab["P6-proposed-B"]["median_erasure_retrains_rel"], d=1),
        "RtiersTwoMedian": pct(-t["two"]["median_vs_best_tuned"], signed=False) if t else "?",
        "RtiersTwoMin": pct(-t["two"]["min_vs_best_tuned"], signed=False) if t else "?",
        "RtiersSingleMedian": pct(t["single"]["median_vs_best_tuned"]) if t else "?",
        "RhfivePtwoMax": pct(p2max, signed=False, d=0),
        "RhfivePtwoMean": pct(float(np.mean([v for k, v in pr.get("violation_rate_mean_by_arrival", {}).items()
                                             if k.startswith("P2-fixed")])), signed=False, d=1) if pr else "?",
        "RtiersTwoVsPseven": pct(t["two"]["median_vs_P7"]) if t else "?",
        "RpracticeVsPone": pct(-pr["P5_cost_vs_practice_median"]["P1-fixed"], signed=False) if pr else "?",
        "RpracticeVsPtwo": pct(pr["P5_cost_vs_practice_median"]["P2-fixed"]) if pr else "?",
    }
    ad_acs = [r for r in real if r["dataset"] in ("adult", "acsincome")]
    cov = [r for r in real if r["dataset"] == "covertype"]
    ratios = [r["calibration_cpu"]["c_a"] / r["calibration_cpu"]["c_s"] for r in real if r["calibration_cpu"]]
    good_ratios = [r["calibration_cpu"]["c_a"] / r["calibration_cpu"]["c_s"] for r in ad_acs if r["calibration_cpu"]]
    m10 = [abs(v) for r in real for v in r["m10_out_of_sample"].values()]
    m10c = [v for r in cov for v in r["m10_out_of_sample"].values()]
    save = [v for r in real for p, v in r["cpu_saving_vs_P0"].items() if p.startswith("P5")]
    m.update({
        "RrealRatioMin": f"{min(good_ratios):.1f}", "RrealRatioMax": f"{max(good_ratios):.1f}",
        "RrealMtenMax": f"{100 * max(m10):.1f}" if m10 else "?",
        "RrealMtenCov": (f"{100 * min(m10c):+.0f} to {100 * max(m10c):+.0f}") if m10c else "?",
        "RrealSaveMin": f"{100 * min(save):.0f}", "RrealSaveMax": f"{100 * max(save):.0f}",
        "RrealAccSpread": f"{max(r['accuracy_spread_pp'] for r in real):.2f}",
        "RrealDfourteen": f"{max(r['D14_mean_shift_days'] for r in real):.1f}",
        "RrealDfourteenMax": f"{max(r['D14_max_shift_days'] for r in real):.1f}",
        "RrealDfourteenMissDesc": "; ".join(
            f"{r['D14_missed']:.0f} of {r['D14_segments']:.0f} segments for {names_ds(r['dataset'])} with {r['learner'].upper()}"
            for r in real if r["D14_missed"] > 0) or "none",
        "RmelevenPfive": f"{m11['policies']['P5-proposed-A']['decision_us_p99']:.0f}",
        "RmelevenOthers": f"{max(v['decision_us_p99'] for k, v in m11['policies'].items() if not k.startswith('P5')):.0f}",
    })
    _ = ratios
    return m


def table_hypotheses(h: dict, mac: dict) -> str:
    c = h["core"]
    rows = [
        ("O2", "0 deadline violations (guarded policies)", f"{c['O2_max_violation_guarded']:.0f} in all grids", "met"),
        ("H1", r"P5 erasure compute $\ge$30\% below P0 (Holm)", f"{mac['RhonePass']}/{mac['RhoneCells']} cells", r"met for $c_a/c_s\ge5$"),
        ("O3", r"P5 total cost $\ge$15\% below best tuned P1/P2", f"{mac['RbtMeet']}/{mac['RcoreCells']} cells; median {mac['RbtMedian']}\\%", "not met"),
        ("--", "P5 vs best fixed $k$ in hindsight (P8)", f"median {mac['RpeightMedian']}\\%; better/worse {mac['RpeightBetter']}/{mac['RpeightWorse']}", "P5 better"),
        ("--", "P5 vs Greedy-D (P7) / MLAP (P9)", f"median {mac['RpsevenMedian']}\\% / {mac['RpnineMedian']}\\%", "tie"),
        ("H3", r"analytic $k^*$ within 15\% of hindsight $k$", f"{mac['RhthreePass']}/{mac['RhthreeN']} Poisson cells", "mostly met"),
        ("H4/O5", r"mean ratio to offline benchmark $\le$1.2", f"{mac['RmsevenMean']} (worst cell {mac['RmsevenMax']})", "met (mean)"),
        ("O4", r"$\ge$20\% piggybacked; $\ge$15\% fewer erasure retrains", f"{mac['RpiggyP']}\\%; {mac['RretrainRed']}\\% fewer", "partly met"),
        ("H2", "hold rule reduces erasure retrains", f"{mac['RpsixRetrain']}\\%", "not supported"),
        ("H5", "bursts raise violations of untuned P1/P2, not P5", f"fixed $k$: {mac['RhfivePtwoMean']}\\% (no burst effect); P5: 0", "not supported"),
        ("--", "two deadline tiers: P5 vs best tuned", f"median $-${mac['RtiersTwoMedian']}\\%", "P5 (and P7) better"),
        ("O7", r"$\le$10\% degradation, $\hat\lambda$ error $\pm$50\%", f"worst {mac['RmtwelveWorst']}\\%", "met"),
    ]
    body = "\n".join(f"{a} & {b} & {r} & {v} \\\\" for a, b, r, v in rows)
    return ("\\begin{widetable}\\centering\\small\n\\caption{Hypotheses and objectives (core grid: "
            f"{mac['RcoreCells']} cells $\\times$ {mac['RcoreSeeds']} seeds; paired Wilcoxon, Holm).}}\\label{{tab:hyp}}\n"
            "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{llll}\\toprule\nID & Target & Result & Verdict\\\\\\midrule\n" + body +
            "\n\\bottomrule\\end{tabular}\\end{adjustbox}\\end{widetable}\n")


def table_tiers(tiers_md: Path) -> str:
    lines = [ln for ln in tiers_md.read_text(encoding="utf-8").splitlines() if ln.startswith("| ") and not ln.startswith("| tiers")]
    out = []
    for ln in lines:
        c = [x.strip() for x in ln.strip("|").split("|")]
        tier, ld, arr, p5, bt, _p1f, _p2f, p7, vbt, vp7, _v = c
        vbt = vbt.split(" ")[0].replace("%", "\\%") + ("$^*$" if "✓" in vbt else "")
        vp7 = vp7.split(" ")[0].replace("%", "\\%") + ("$^*$" if "✓" in vp7 else "")
        out.append(f"{tier} & {ld} & {arr} & {p5} & {bt} & {p7} & {vbt} & {vp7} \\\\")
    return ("\\begin{table}[!t]\\centering\\footnotesize\n\\caption{Single vs.\\ two deadline tiers: cost per day (30 seeds). "
            "$^*$ Holm-adjusted Wilcoxon $p<0.05$.}\\label{tab:tiers}\n\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{lllrrrrr}\\toprule\n"
            "tiers & $\\lambda\\Delta$ & arrivals & P5 & best tuned & P7 & P5 vs tuned & P5 vs P7\\\\\\midrule\n"
            + "\n".join(out) + "\n\\bottomrule\\end{tabular}\\end{adjustbox}\\end{table}\n")


def table_real(real: list[dict]) -> str:
    names = {"adult": "Adult", "acsincome": "ACSIncome GA", "covertype": "Covertype"}
    out = []
    for r in real:
        cal = r["calibration_cpu"] or {}
        ratio = f"{cal['c_a'] / cal['c_s']:.1f}" if cal else "--"
        m10 = ", ".join(f"{100 * v:+.0f}" for v in r["m10_out_of_sample"].values()) or "--"
        p5 = next((v for p, v in r["cpu_saving_vs_P0"].items() if p.startswith("P5")), float("nan"))
        out.append(f"{names.get(r['dataset'], r['dataset'])} & {r['learner'].upper()} & {r['seeds']} & {r['refreshes_per_seed']:.0f} & "
                   f"{ratio} & {m10} & {100 * p5:.0f}\\% & {r['M9_failures_total']:.0f} & {r['accuracy_spread_pp']:.2f} \\\\")
    return ("\\begin{widetable}\\centering\\small\n\\caption{Real SISA retraining. Ratio $c_a/c_s$ from CPU-time calibration; M10 = out-of-sample "
            "error (\\%) of the cost model calibrated on P0+P3 for P5/P7/P9; saving = P5 erasure CPU below P0; M9 = records "
            "found in the model after erasure; accuracy spread across policies in percentage points.}\\label{tab:real}\n"
            "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{llrrrlrrr}\\toprule\n"
            "Data & Learner & Seeds & Refreshes & $c_a/c_s$ & M10 (\\%) & Saving & M9 & Acc.\\ spread\\\\\\midrule\n"
            + "\n".join(out) + "\n\\bottomrule\\end{tabular}\\end{adjustbox}\\end{widetable}\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--m11", required=True)
    ap.add_argument("--tiers-md", default="paper/tables/tiers.md")
    ap.add_argument("--out", default="paper/generated")
    ap.add_argument("--core-seeds", type=int, default=30)
    ap.add_argument("--other-seeds", type=int, default=10)
    ap.add_argument("--tune-seeds", type=int, default=5)
    ap.add_argument("--lam-window", default="0.5")
    ap.add_argument("--mdp", default="docs/theory/mdp_study.json")
    ap.add_argument("--adv", default="docs/theory/adversarial_study.json")
    a = ap.parse_args(argv)
    h, real, m11 = json.load(open(a.hyp, encoding="utf-8")), json.load(open(a.real, encoding="utf-8")), json.load(open(a.m11, encoding="utf-8"))
    mac = macros(h, real, m11, {"core_seeds": a.core_seeds, "other_seeds": a.other_seeds, "tune_seeds": a.tune_seeds,
                                "lam_window": a.lam_window})
    if Path(a.mdp).exists():
        md = json.load(open(a.mdp, encoding="utf-8"))
        gaps = [r["gap_renewal_vs_opt"] for r in md]
        st = [r["structure"] for r in md]
        mac.update({
            "RmdpSettings": str(len(md)), "RmdpMedianGap": f"{100 * float(np.median(gaps)):.2f}",
            "RmdpMaxGap": f"{100 * max(gaps):.1f}", "RmdpStaticMax": f"{100 * max(r['gap_static_vs_opt'] for r in md):.0f}",
            "RmdpAgeViol": str(sum(x["monotone_in_age_violations"] for x in st)),
            "RmdpShardViol": str(sum(x["more_shards_triggers_retrain"] for x in st)),
            "RmdpNViol": str(sum(x["monotone_in_n_violations"] for x in st)),
            "RmdpNChecks": f"{sum(x['checks_n'] for x in st) / 1e6:.1f}",
        })
    if Path(a.adv).exists():
        adv = json.load(open(a.adv, encoding="utf-8"))
        def worst(pol, setting, r):
            return max(x["ratio"] for x in adv if x["policy"] == pol and x["setting"] == setting and x["max_refreshes"] == r)
        settings = sorted({x["setting"] for x in adv})
        mac["RadvNoRef"] = f"{max(worst(p, s_, 0) for p in ('P5', 'P7', 'P9') for s_ in settings):.2f}"
        mac["RadvRef"] = f"{max(worst(p, s_, 3) for p in ('P5', 'P7', 'P9') for s_ in settings):.2f}"
        tcp = next(s_ for s_ in settings if s_.startswith("tcp"))
        mac["RadvTcpNoRef"] = f"{worst('P7', tcp, 0):.2f}"
        mac["RadvTcpRef"] = f"{worst('P7', tcp, 3):.2f}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.tex").write_text("% generated by erasure.viz.paper_numbers — do not edit by hand\n" +
                                     "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(mac.items())) + "\n", encoding="utf-8")
    (out / "table_hypotheses.tex").write_text(table_hypotheses(h, mac), encoding="utf-8")
    (out / "table_tiers.tex").write_text(table_tiers(Path(a.tiers_md)), encoding="utf-8")
    (out / "table_real.tex").write_text(table_real(real), encoding="utf-8")
    print(f"{len(mac)} macros -> {out}")
    _ = np
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
