"""Deadline-aware erasure scheduling — MVP demo.

Run:  pip install -r requirements-demo.txt  &&  streamlit run app/streamlit_app.py
Tabs: Simulate · Replay a log · Experiment results · Real training · How it works
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from erasure.demo import (
    DEMO_POLICIES,
    REPO,
    SAMPLE_LOG,
    ledger_jsonl,
    load_hypotheses,
    load_real_summary,
    make_spec,
    pending_timeline,
    report_json,
    report_markdown,
    run_demo,
    run_on_trace,
    tamper,
    trace_from_bytes,
)

st.set_page_config(page_title="Deadline-aware erasure scheduling", layout="wide")
st.title("Deadline-aware erasure scheduling")
st.caption("When should a sharded (SISA) model retrain to honour erasure requests before a hard deadline, "
           "at minimum compute and exposure — reusing drift refreshes for free? Units: days; costs in model units.")

POLICY_HELP = {
    "P0": "retrain on every request (no deadline guard)", "P2": "fixed batch size k = 10 (no guard)", "P3": "wait until the deadline guard",
    "P5": "proposed: renewal-optimal k* + exposure trigger + deadline guard", "P7": "Greedy-D: exposure = retrain cost",
    "P9": "MLAP OnlTree (online JRP algorithm)",
}


@st.cache_resource(show_spinner="Simulating…", max_entries=16)
def _simulate(lam_delta, delta, arrival, refresh, tiers, c_a, h, S, seed, pols):
    spec = make_spec(lam_delta, delta, arrival, refresh, c_a, h, S, tiers, list(pols))
    return spec.h, run_demo(spec, int(seed))


@st.cache_resource(show_spinner="Replaying log…", max_entries=8)
def _replay(data: bytes, pols, c_a, c_s, h, rho, rho_refresh):
    return run_on_trace(trace_from_bytes(data), list(pols), c_a, c_s, h, rho, rho_refresh)


def results_block(out: dict, h: float, key: str) -> None:
    """Shared view: metrics table, pending timeline, compliance report + downloads, ledger tamper demo."""
    df = pd.DataFrame(out["rows"]).set_index("policy").rename(columns={
        "cost_rate": "cost/day", "M1_compute": "compute", "M4_exposure_integral": "exposure (req-days)",
        "M3_sla_violation_rate": "missed deadlines", "M2_latency_max": "max latency (d)",
        "M5_erasure_retrains": "erasure retrains", "M6_piggyback_rate": "piggybacked"})
    st.dataframe(df.style.format("{:.3f}"), width="stretch")
    pick = st.selectbox("Inspect policy", list(out["results"]), key=f"{key}-pick",
                        index=max(0, [n.startswith("P5") for n in out["results"]].index(True)) if any(
                            n.startswith("P5") for n in out["results"]) else 0)
    res, m = out["results"][pick]
    ts, pending = pending_timeline(res)
    st.markdown("**Pending requests over time**")
    st.line_chart(pd.DataFrame({"pending requests": pending}, index=pd.Index(ts, name="day")), height=220)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(report_markdown(res, m, h))
        d1, d2 = st.columns(2)
        d1.download_button("Report (JSON)", report_json(res, m, h), f"{pick}_report.json", "application/json", key=f"{key}-rj")
        d2.download_button("Ledger (JSONL)", ledger_jsonl(res), f"{pick}_ledger.jsonl", "application/jsonl", key=f"{key}-lj")
    with c2:
        st.markdown("#### Tamper-evident ledger")
        ok, _ = res.ledger.verify()
        st.write(f"{len(res.ledger)} entries · chain verified: **{ok}** · head `{res.ledger.head[:16]}…`")
        last = max(len(res.ledger) - 1, 0)
        idx = st.number_input("Alter entry #", 0, last, min(10, last), key=f"{key}-idx")
        if st.button("Tamper with this entry", key=f"{key}-tamper"):
            ok2, bad = tamper(res, int(idx)).verify()
            st.error(f"Chain verified: {ok2} — verification breaks at entry {bad}")


tab_sim, tab_replay, tab_exp, tab_real, tab_how = st.tabs(
    ["Simulate", "Replay a log", "Experiment results", "Real training", "How it works"])

with tab_sim:
    with st.form("scenario"):
        c = st.columns(4)
        lam_delta = c[0].select_slider("Requests per deadline (λΔ)", [5, 20, 50, 200, 500], value=50)
        delta = c[1].select_slider("Deadline Δ (days)", [1.0, 7.0, 30.0], value=7.0)
        arrival = c[2].selectbox("Arrivals", ["poisson", "mmpp5", "mmpp20"], index=1,
                                 help="mmppX: bursts at X× the calm rate, same mean")
        refresh = c[3].select_slider("Drift refreshes per Δ", [0.0, 0.3, 1.0, 2.0], value=0.3)
        c = st.columns(4)
        tiers = c[0].selectbox("Deadline tiers", ["single", "two"], help="two: 30% of requests have Δ/7")
        c_a = c[1].select_slider("Setup cost c_a (c_s = 1)", [0.5, 5.0, 50.0], value=5.0)
        h = c[2].select_slider("Exposure weight h", [0.05, 0.15, 0.5, 1.5, 5.0], value=0.5)
        S = c[3].select_slider("Shards S", [5, 10, 20, 50], value=20)
        c = st.columns([3, 1])
        pols = c[0].multiselect("Policies", DEMO_POLICIES, default=DEMO_POLICIES,
                                format_func=lambda p: f"{p} — {POLICY_HELP[p]}")
        seed = c[1].number_input("Seed", 0, 10_000, 1)
        st.form_submit_button("Run", type="primary")
    if not pols:
        st.info("Pick at least one policy.")
    else:
        h_used, out = _simulate(lam_delta, delta, arrival, refresh, tiers, c_a, h, S, int(seed), tuple(pols))
        results_block(out, h_used, "sim")

with tab_replay:
    st.markdown("Replay an event-time request log (JSON Lines, ordered by seen time; format of "
                "`erasure.stream.replay`). Every policy processes the same log as a streaming operator.")
    up = st.file_uploader("Request log (.jsonl)", type=["jsonl"])
    data = up.getvalue() if up is not None else (SAMPLE_LOG.read_bytes() if SAMPLE_LOG.exists() else None)
    if up is None and data is not None:
        st.caption(f"Using the bundled sample log (`{SAMPLE_LOG.relative_to(REPO)}`: bursty arrivals, two deadline tiers). "
                   "P0 has no deadline guard, so it can miss short deadlines when its retrain queue backs up.")
    c = st.columns(5)
    rpols = c[0].multiselect("Policies", DEMO_POLICIES, default=["P0", "P3", "P5", "P7"], key="rp")
    r_ca = c[1].number_input("c_a", 0.0, 500.0, 5.0)
    r_cs = c[2].number_input("c_s", 0.0, 100.0, 1.0)
    r_h = c[3].number_input("h", 0.0, 50.0, 0.5)
    r_rho = c[4].number_input("ρ (days)", 0.0, 5.0, 0.14)
    if data is None:
        st.info("Upload a log to start.")
    elif rpols:
        try:
            out = _replay(data, tuple(rpols), r_ca, r_cs, r_h, r_rho, 0.5)
            tr = out["trace"]
            st.write(f"{len(tr.requests)} requests · {len(tr.refresh_starts)} refreshes · S = {tr.S} · horizon {tr.horizon:.1f} d")
            results_block(out, r_h, "replay")
        except (ValueError, KeyError) as e:
            st.error(f"Could not replay this log: {e}")

with tab_exp:
    st.markdown("Simulation study: 81 core scenarios × 30 seeds plus sensitivity, Pareto-over-h, robustness and "
                "deadline-tier grids (all guarded policies: zero missed deadlines). Source: `paper/tables/`.")
    rows = load_hypotheses()
    if rows:
        st.table(pd.DataFrame(rows))
    figs = REPO / "paper" / "figures"
    c1, c2 = st.columns(2)
    for col, name, cap in ((c1, "cost_vs_load.png", "Cost relative to the best fixed batch size in hindsight"),
                           (c2, "gk_curve.png", "Why refreshes and deadlines change the best batch size"),
                           (c1, "pareto_h.png", "Compute vs exposure as the exposure weight h varies"),
                           (c2, "robustness.png", "P5 under ±50% request-rate estimation error")):
        if (figs / name).exists():
            col.image(str(figs / name), caption=cap, width="stretch")
    tiers_md = REPO / "paper" / "tables" / "tiers.md"
    if tiers_md.exists():
        with st.expander("Deadline tiers: full table"):
            st.markdown(tiers_md.read_text(encoding="utf-8"))

with tab_real:
    st.markdown("Real SISA retraining (scikit-learn shards; drift refreshes from River ADWIN; each erasure retrain = "
                "load + fit + validate + deploy, timed). Source: `results_archive/real/summary.json`.")
    real = load_real_summary()
    if real:
        st.dataframe(pd.DataFrame(real), width="stretch", hide_index=True)
    rep_dir = REPO / "results_archive" / "real" / "reports"
    reps = sorted(rep_dir.glob("*.md")) if rep_dir.exists() else []
    if reps:
        pick = st.selectbox("Sample compliance report (Adult, logistic regression)", reps, format_func=lambda p: p.stem.split("_", 1)[1])
        st.markdown(Path(pick).read_text(encoding="utf-8").replace("# Erasure compliance report", "#### Erasure compliance report", 1)
                    .replace("\n## Limits", "\n##### Limits"))

with tab_how:
    c1, c2 = st.columns([3, 2])
    pipe = REPO / "paper" / "figures" / "pipeline.png"
    if pipe.exists():
        c1.image(str(pipe), width="stretch")
    c2.markdown("""
**On every event the controller (P5):**
1. **Deadline guard** — if the earliest pending deadline is within 2ρ, retrain now.
2. **Batch threshold** — if at least *k\\** requests are pending, retrain the affected shards.
   *k\\** minimises the renewal-reward cost given the estimated request rate, refresh rate and deadline.
3. **Exposure trigger** — if the exposure already accrued equals the cost of a retrain, retrain.
4. Otherwise **wait**: a drift refresh may erase the whole batch for free.

Every decision is written to a SHA-256 hash-chained ledger with a reason code, and each run produces a compliance report.
""")
