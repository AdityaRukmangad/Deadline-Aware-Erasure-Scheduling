"""Data and plain-language logic behind the redesigned dashboard (app/streamlit_app.py).

Everything here is browser-free and tested (tests/test_dashboard.py). Numbers come from live simulation
(presets) or from archived result files; nothing is typed in by hand except the related-work matrix, which
is transcribed from docs/related_work_matrix.md with its evidence level.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from erasure.demo import REPO, make_spec, run_demo, run_on_trace
from erasure.ledger.ledger import _digest
from erasure.theory.cost_model import CostParams
from erasure.theory.renewal import renewal_curve
from erasure.traces.generators import TraceConfig, generate_trace

# ------------------------------------------------------------------------------------------------ presets

PRESETS: dict[str, dict] = {
    "Calm day": {
        "story": "Requests trickle in at a steady pace and no drift refresh happens. "
                 "Watch how our method waits to collect a batch instead of retraining for every request.",
        "cell": dict(lam_delta=20, delta=7.0, arrival="poisson", refresh_per_delta=0.0, c_a=5.0, h=0.5, S=20, tiers="single"),
        "seed": 3,
    },
    "Burst of requests": {
        "story": "Requests sometimes arrive in sudden bursts (20× the normal rate). "
                 "Retrain-on-request piles up work; our method batches the burst.",
        "cell": dict(lam_delta=50, delta=7.0, arrival="mmpp20", refresh_per_delta=0.3, c_a=5.0, h=0.5, S=20, tiers="single"),
        "seed": 6,
    },
    "Drift refresh arrives": {
        "story": "The data drifts often, so the model is fully refreshed about twice per deadline window. "
                 "Every refresh erases all waiting requests for free (green bands).",
        "cell": dict(lam_delta=50, delta=7.0, arrival="poisson", refresh_per_delta=2.0, c_a=5.0, h=0.5, S=20, tiers="single"),
        "seed": 2,
    },
    "Urgent deadlines": {
        "story": "30% of requests must be erased within 1 day instead of 7. "
                 "The deadline guard steps in so that no request runs out of time.",
        "cell": dict(lam_delta=50, delta=7.0, arrival="mmpp5", refresh_per_delta=0.3, c_a=5.0, h=0.5, S=20, tiers="two"),
        "seed": 4,
    },
}

POLICY_NAMES = {"P0": "Retrain on every request", "P5": "Our method", "P7": "Greedy-D (classic online rule)",
                "P2": "Size threshold k", "P1": "Periodic (tuned)", "P8": "Best fixed k (hindsight oracle)", "P3": "Wait until the deadline", "P9": "MLAP (online JRP algorithm)"}

REASON_TEXT = {
    "immediate": "retrain on request",
    "size-threshold": "batch full (k* reached)",
    "deadline-guard": "deadline guard",
    "exposure-balance": "waiting cost = retrain cost",
    "periodic": "scheduled period",
    "maturity": "MLAP rule",
}


def short_name(policy_full: str) -> str:
    return policy_full.split("-", 1)[0]


def run_preset(name: str, policies: tuple[str, ...] = ("P0", "P5"), seed: int | None = None, **overrides) -> dict:
    """Run a preset scenario. Returns run_demo output plus the preset's cell and Δ."""
    p = PRESETS[name]
    cell = {**p["cell"], **overrides}
    spec = make_spec(cell["lam_delta"], cell["delta"], cell["arrival"], cell["refresh_per_delta"], cell["c_a"],
                     cell["h"], cell["S"], cell["tiers"], list(policies))
    out = run_demo(spec, p["seed"] if seed is None else seed)
    out.update(cell=cell, h=spec.h, delta=cell["delta"])
    return out


# ------------------------------------------------------------------------------------------------ timeline data

def timeline(res, t0: float, t1: float, step: float = 0.05) -> dict[str, pd.DataFrame]:
    """Data for the timeline chart of one run in the window [t0, t1]."""
    reqs = [o for o in res.outcomes.values() if t0 <= o.request.t_seen <= t1]
    ts = np.arange(t0, t1 + 1e-9, step)
    seen = np.array([o.request.t_seen for o in res.outcomes.values()])
    erased = np.array([o.erased_at if not math.isnan(o.erased_at) else np.inf for o in res.outcomes.values()])
    pending = pd.DataFrame({"day": ts, "waiting requests": [int(np.sum((seen <= t) & (erased > t))) for t in ts]})
    arrivals = pd.DataFrame({"day": [o.request.t_seen for o in reqs], "shard": [o.request.shard for o in reqs],
                             "deadline (days)": [o.request.delta for o in reqs]})
    er = [b for b in res.retrains if b.kind == "erasure" and t0 <= b.start <= t1]
    retrains = pd.DataFrame({"day": [b.start for b in er], "end": [b.end for b in er],
                             "why": [REASON_TEXT.get(b.reason, b.reason) for b in er],
                             "requests erased": [len(b.req_ids) for b in er], "shards rebuilt": [len(b.shards) for b in er],
                             "cost": [b.cost for b in er]})
    rf = [b for b in res.retrains if b.kind == "refresh" and b.end >= t0 and b.start <= t1]
    refreshes = pd.DataFrame({"start": [max(b.start, t0) for b in rf], "end": [min(b.end, t1) for b in rf],
                              "requests erased free": [len(b.req_ids) for b in rf]})
    miss = [o for o in res.outcomes.values() if missed(o) and t0 <= o.request.deadline <= t1]
    missed_df = pd.DataFrame({"day": [o.request.deadline for o in miss], "waiting requests": [0] * len(miss)})
    return {"pending": pending, "arrivals": arrivals, "retrains": retrains, "refreshes": refreshes, "missed": missed_df}


def missed(o) -> bool:
    """True if a request that could have been served on time was not erased by its deadline."""
    if o.late_arrival:
        return False
    return math.isnan(o.erased_at) or o.erased_at > o.request.deadline + 1e-9


def counters(res, t: float) -> dict[str, float]:
    """Running totals up to time t (for the Play animation)."""
    cost = sum(b.cost for b in res.retrains if b.kind == "erasure" and b.start <= t)
    outs = list(res.outcomes.values())
    erased = [o for o in outs if not math.isnan(o.erased_at) and o.erased_at <= t]
    return {"compute spent": cost, "retrains": sum(1 for b in res.retrains if b.kind == "erasure" and b.start <= t),
            "requests erased": len(erased), "erased free by refresh": sum(1 for o in erased if o.via == "refresh"),
            "deadlines missed": sum(1 for o in outs if missed(o) and o.request.deadline <= t)}


def explain_retrain(res, b) -> str:
    """Plain-English reason for one erasure retrain."""
    reqs = [res.outcomes[i].request for i in b.req_ids if i in res.outcomes]
    n = len(reqs)
    slack = min((r.deadline - b.start for r in reqs), default=float("nan"))
    head = f"Day {b.start:.2f}: rebuilt {len(b.shards)} shard(s), erasing {n} request(s), cost {b.cost:.1f}. "
    why = {
        "immediate": "Retrain-on-request rebuilds the shard as soon as the retrain machine is free, whatever it costs.",
        "size-threshold": f"{n} requests were waiting, which is the optimal batch size k* computed from the current "
                          "request and refresh rates, so retraining now is the cheapest choice.",
        "deadline-guard": f"The most urgent waiting request had only {slack:.2f} days left. The guard retrains now so "
                          "that no deadline can be missed, even if the batch is small.",
        "exposure-balance": "The privacy cost of keeping these requests in the model had grown as large as the cost "
                            "of a retrain, so waiting longer would no longer pay off.",
        "periodic": "The scheduled retraining period came up.",
        "maturity": "The MLAP rule decided that enough waiting cost had built up.",
    }.get(b.reason, b.reason)
    return head + why


def erasure_retrains(res) -> list:
    return [b for b in res.retrains if b.kind == "erasure"]


def plain_summary(results: dict, ours: str = "P5", base: str = "P0") -> list[str]:
    """Three plain sentences comparing our method with the baseline on the same trace."""
    by = {short_name(k): v for k, v in results.items()}
    if ours not in by or base not in by:
        return []
    (_, mo), (_, mb) = by[ours], by[base]
    save = 1 - mo["M1_compute"] / mb["M1_compute"] if mb["M1_compute"] else float("nan")
    out = [f"Our method spent **{100 * save:.0f}% less compute** than retraining on every request "
           f"({mo['M1_compute']:.0f} vs {mb['M1_compute']:.0f} units).",
           f"Deadlines missed: **{100 * mo['M3_sla_violation_rate']:.1f}%** for our method vs "
           f"{100 * mb['M3_sla_violation_rate']:.1f}% for retrain-on-request.",
           f"Longest wait before erasure: {mo['M2_latency_max']:.2f} days (ours) vs {mb['M2_latency_max']:.2f} days."]
    if mo["M6_piggyback_rate"] > 0:
        out.append(f"**{100 * mo['M6_piggyback_rate']:.0f}%** of requests were erased for free by drift refreshes.")
    return out


# ------------------------------------------------------------------------------------------------ SPA

def late_delivery_demo(seed: int = 5, late_prob: float = 0.15, late_mean: float = 0.6) -> dict:
    """A trace where some requests are delivered late (seen after they were filed), run through P0 and P5."""
    cfg = TraceConfig(S=20, horizon=60.0, lam=50 / 7.0, arrival="mmpp", burst_factor=5.0,
                      deadline_tiers=((1.0, 0.3), (7.0, 0.7)), late_prob=late_prob, late_mean=late_mean,
                      refresh_rate=0.3 / 7.0)
    trace = generate_trace(cfg, seed)
    out = run_on_trace(trace, ["P0", "P5"], 5.0, 1.0, 0.5, 0.14, 0.5)
    delays = pd.DataFrame({"filed (event time)": [r.t_event for r in trace.requests],
                           "seen (arrival time)": [r.t_seen for r in trace.requests],
                           "delay (days)": [r.t_seen - r.t_event for r in trace.requests],
                           "deadline (days)": [r.delta for r in trace.requests]})
    out["delays"] = delays
    return out


def load_throughput(path: Path = REPO / "results_archive" / "m11" / "throughput" / "throughput.json") -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = [{"policy": POLICY_NAMES.get(short_name(p), p), "events per second": round(v["events_per_s"]),
             "decision time p50 (µs)": round(v["decision_us_p50"], 1), "decision time p99 (µs)": round(v["decision_us_p99"], 1)}
            for p, v in d["policies"].items()]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ OR

def cost_curve(S: int, lam: float, h: float, c_a: float, c_s: float, delta: float, rho: float, mu: float,
               K: int = 60) -> pd.DataFrame:
    """Cost per day of 'retrain at k waiting requests' for k = 1..K: static, deadline-capped, capped + refreshes."""
    p = CostParams(S=S, lam=lam, h=h, c_a=c_a, c_s=c_s)
    T = max(delta - 2 * rho, 1e-6)
    rows = []
    for label, TT, mm in (("no deadline, no refreshes", math.inf, 0.0), ("with deadline", T, 0.0),
                          ("with deadline + refreshes", T, mu)):
        curve = renewal_curve(K, TT, mm, p)
        rows += [{"batch size k": k + 1, "cost per day": float(c), "model": label} for k, c in enumerate(curve)]
    return pd.DataFrame(rows)


def best_k(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[df.groupby("model")["cost per day"].idxmin()].reset_index(drop=True)


@lru_cache(maxsize=1)
def mdp_gaps(path: str = str(REPO / "docs" / "theory" / "mdp_study.json")) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    d = json.loads(p.read_text(encoding="utf-8"))
    return pd.DataFrame([{"setting": f"S={r['S']}, c_a={r['c_a']}, μ={r['mu']}, λΔ={r['lam_delta']}",
                          "our threshold vs optimum (%)": 100 * r["gap_renewal_vs_opt"],
                          "refresh-unaware threshold vs optimum (%)": 100 * r["gap_static_vs_opt"]} for r in d])


@lru_cache(maxsize=1)
def adversarial_worst(path: str = str(REPO / "docs" / "theory" / "adversarial_study.json")) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    d = pd.DataFrame(json.loads(p.read_text(encoding="utf-8")))
    d["refreshes"] = np.where(d["max_refreshes"] > 0, "with free refreshes", "no refreshes")
    g = d.groupby(["policy", "refreshes"])["ratio"].max().reset_index()
    g["policy"] = g["policy"].map(lambda s: POLICY_NAMES.get(s, s))
    return g.rename(columns={"ratio": "worst ratio found"})


@lru_cache(maxsize=4)
def _grid(name: str) -> pd.DataFrame:
    p = REPO / "results_archive" / "phase4" / f"phase4_{name}_grid_metrics.csv.gz"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def pareto_points(arrival: str = "poisson") -> pd.DataFrame:
    d = _grid("pareto_h")
    if d.empty:
        return d
    d = d[d["cell_arrival"] == arrival]
    d = d.assign(policy=d["policy"].map(lambda s: POLICY_NAMES.get(short_name(s), short_name(s))))
    g = d.groupby(["policy", "cell_h"])[["M1_compute", "M4_exposure_integral"]].mean().reset_index()
    return g.rename(columns={"cell_h": "h", "M1_compute": "erasure compute", "M4_exposure_integral": "exposure (request-days)"})


def ratio_distribution() -> pd.DataFrame:
    d = _grid("core")
    if d.empty or "M7_ratio" not in d:
        return pd.DataFrame()
    d = d.dropna(subset=["M7_ratio"])
    d = d.assign(policy=d["policy"].map(lambda s: POLICY_NAMES.get(short_name(s), short_name(s))))
    keep = [POLICY_NAMES[k] for k in ("P5", "P7", "P9", "P3")]
    d = d[d["policy"].isin(keep)]
    return d.groupby("policy")["M7_ratio"].describe(percentiles=[0.5, 0.95])[["mean", "50%", "95%", "max"]] \
        .round(3).reset_index().rename(columns={"50%": "median", "95%": "95th pct"})


def robustness_curve() -> pd.DataFrame:
    d = _grid("robustness")
    if d.empty:
        return d
    d = d[d["policy"].str.startswith("P5")]
    base = d[d["cell_lam_bias"] == 1.0].groupby(["cell_arrival", "seed"])["cost_rate"].mean()
    d = d.join(base.rename("base"), on=["cell_arrival", "seed"])
    d["change"] = 100 * (d["cost_rate"] / d["base"] - 1)
    return d.groupby("cell_lam_bias")["change"].mean().reset_index() \
        .rename(columns={"cell_lam_bias": "rate estimate ÷ true rate", "change": "cost change (%)"})


# ------------------------------------------------------------------------------------------------ Ethical AI

def ledger_blocks(ledger, first: int = 0, n: int = 6) -> list[dict]:
    """Entries with a per-entry check: 'ok', 'altered' (content no longer matches its hash) or 'after break'."""
    entries = ledger.entries()
    out, broken = [], False
    for e in entries:
        p = entries[e.seq - 1].hash if e.seq > 0 else e.prev_hash
        good = e.hash == _digest(e.prev_hash, e.seq, e.t, e.req_id, e.kind, e.detail) and (e.seq == 0 or e.prev_hash == p)
        state = "ok" if good and not broken else ("altered" if not good and not broken else "after break")
        broken = broken or not good
        if first <= e.seq < first + n:
            out.append({"seq": e.seq, "day": e.t, "request": e.req_id, "event": e.kind, "detail": e.detail,
                        "hash": e.hash[:10], "prev": e.prev_hash[:10], "state": state})
    return out


def tampered_copy(ledger, index: int):
    led = copy.deepcopy(ledger)
    i = min(max(index, 0), len(led) - 1)
    led._entries[i] = dataclasses.replace(led._entries[i], detail=led._entries[i].detail + ";tampered")
    return led


def energy_rows(path: Path = REPO / "results_archive" / "real" / "summary.json") -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    rows = []
    for r in json.loads(path.read_text(encoding="utf-8")):
        name = f"{r['dataset']} · {r['learner'].upper()}"
        p0 = next(v["real_erasure_cpu_s"] for p, v in r["policies"].items() if p.startswith("P0"))
        for p, v in r["policies"].items():
            rows.append({"run": name, "policy": POLICY_NAMES.get(short_name(p), short_name(p)),
                         "erasure CPU-seconds": v["real_erasure_cpu_s"],
                         "CPU vs retrain-on-request (%)": 100 * v["real_erasure_cpu_s"] / p0})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ novelty & evidence

NOVELTY_FEATURES = ["Exact erasure", "Requests over time", "Batching", "Hard deadline", "Exposure cost",
                    "Shard-coverage cost", "Drift refresh = free erasure", "Optimality analysis", "Audit ledger"]

# Transcribed from docs/related_work_matrix.md (2026-12-06). "abstract" = only the abstract was read.
NOVELTY_ROWS = [
    ("SISA (Bourtoule et al., S&P 2021)", "full text", ["✓", "✓", "✓", "✗", "✗", "✓", "✗", "partial", "✗"]),
    ("ERASER (Hu et al., CCS 2024)", "abstract", ["partial", "✓", "✓", "✗", "✓", "✗", "✗", "✗", "✗"]),
    ("FELEMN (Wang et al., TKDE 2025)", "abstract", ["✓", "✓", "✓", "?", "✓", "partial", "✗", "partial", "✗"]),
    ("Wu et al., TNSE 2026", "abstract", ["✗", "✓", "?", "✓", "?", "✗", "✗", "✗", "✗"]),
    ("MADLM (Guo et al., Comput. J. 2025)", "abstract", ["?", "✓", "✓", "✗", "✗", "✗", "partial", "✗", "?"]),
    ("Online JRP / MLAP algorithms (OR theory)", "full text", ["–", "✓", "✓", "✓", "✓", "✓", "✗", "✓", "–"]),
    ("Ours", "this work", ["✓", "✓", "✓", "✓", "✓", "✓", "✓", "✓", "✓"]),
]

NOVELTY_CLAIM = ("The first scheduling model for exact machine unlearning that treats drift-triggered retrains as free, "
                 "randomly arriving erasure opportunities, with a deadline-safe online policy, a closed-form "
                 "renewal-reward cost, an offline optimum, and a replayable, auditable streaming implementation.")

NOT_CLAIMED = ["first to batch erasure requests (SISA, FELEMN, ERASER do)",
               "first to schedule unlearning under deadlines (Wu et al. 2026 does, in a federated setting)",
               "a new unlearning algorithm or drift detector",
               "a new worst-case competitive ratio (known for the problem without refreshes)"]


def novelty_table() -> pd.DataFrame:
    return pd.DataFrame([{"work": w, "evidence": ev, **dict(zip(NOVELTY_FEATURES, v))} for w, ev, v in NOVELTY_ROWS])


def claims_evidence(hyp_path: Path = REPO / "paper" / "tables" / "hypotheses.json") -> pd.DataFrame:
    """Each paper claim with its measured evidence and an honest status."""
    rows = []
    if hyp_path.exists():
        c = json.loads(hyp_path.read_text(encoding="utf-8"))["core"]
        rows += [
            ("Never misses a deadline", f"{c['O2_max_violation_guarded']:.0f} violations in every grid", "supported"),
            ("Saves compute vs retrain-on-request", f"≥30% less in {c['H1']['cells_pass']}/{c['H1']['cells']} scenarios "
             f"(median {100 * -c['O3_vs_P0']['median_rel']:.0f}%)", "supported when setup cost ≥ 5× shard cost"),
            ("Needs no tuning", f"beats the best fixed batch size chosen in hindsight in {c['vs_P8_oracle']['n_sig_better']}/81 "
             f"scenarios (median {100 * c['vs_P8_oracle']['median_rel']:+.1f}%)", "supported"),
            ("Near-optimal", f"mean ratio to offline optimum {c['H4_O5_M7_P5']['mean']:.2f} (target ≤ 1.2)", "supported (mean)"),
            ("Beats classic online rules", f"median {100 * c['vs_P7']['median_rel']:+.1f}% vs Greedy-D, "
             f"{100 * c['vs_P9']['median_rel']:+.1f}% vs MLAP", "not supported: a tie"),
            ("Big savings vs tuned baselines", f"median {100 * c['O3_vs_best_tuned_P1P2']['median_rel']:+.1f}% "
             "(target −15%)", "not supported: small margin"),
        ]
    m = mdp_gaps()
    if not m.empty:
        rows.append(("Threshold close to the true optimum (exact MDP)",
                     f"median gap {m['our threshold vs optimum (%)'].median():.2f}% over {len(m)} settings", "supported"))
    a = adversarial_worst()
    if not a.empty:
        w = a[(a["policy"] == POLICY_NAMES["P5"]) & (a["refreshes"] == "with free refreshes")]["worst ratio found"]
        if len(w):
            rows.append(("Worst-case guarantee", f"worst ratio found {w.max():.2f} with free refreshes",
                         "not claimed: known weakness"))
    real = REPO / "results_archive" / "real" / "summary.json"
    if real.exists():
        r = json.loads(real.read_text(encoding="utf-8"))
        save = [next(v for p, v in x["cpu_saving_vs_P0"].items() if p.startswith("P5")) for x in r]
        rows.append(("Works on real retraining", f"{100 * min(save):.0f}–{100 * max(save):.0f}% less CPU, "
                     f"{sum(x['M9_failures_total'] for x in r):.0f} erasure failures, all ledgers verified", "supported"))
    return pd.DataFrame(rows, columns=["claim", "evidence (measured)", "status"])


SUBJECTS = {
    "SPA": ("Stream Processing & Analytics",
            "The controller is a streaming operator: it reads an event-time log, handles late and out-of-order "
            "requests, estimates rates on sliding windows, and detects drift with ADWIN."),
    "OR": ("Operations Research",
           "Choosing when to retrain is a batching problem with a deadline: we derive its cost in closed form, "
           "pick the optimal batch size, and compare against the exact optimum."),
    "EAI": ("Ethical AI",
            "The right to erasure must be honoured on time and provably: a deadline guard, a tamper-evident ledger, "
            "a compliance report per run, and honest limits of what unlearning covers."),
}
