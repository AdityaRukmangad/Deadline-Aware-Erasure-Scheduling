"""Deadline-aware erasure scheduling — dashboard.

Run:  pip install -r requirements-demo.txt  &&  streamlit run app/streamlit_app.py
Tabs: Overview · Live demo · Stream Processing · Operations Research · Ethical AI · Novelty & evidence
All logic lives in erasure.dashboard / erasure.demo (tested); this file only lays out the page.
"""

import time

import altair as alt
import pandas as pd
import streamlit as st

from erasure import dashboard as D
from erasure.demo import REPO, SAMPLE_LOG, ledger_jsonl, load_real_summary, report_json, report_markdown, \
    run_on_trace, trace_from_bytes

st.set_page_config(page_title="When to forget — erasure scheduling", layout="wide")

REASON_COLORS = alt.Scale(domain=list(D.REASON_TEXT.values()),
                          range=["#7f7f7f", "#1f77b4", "#d62728", "#ff7f0e", "#9467bd", "#8c564b"])


# ------------------------------------------------------------------------------------------------ helpers

@st.cache_resource(show_spinner="Running the scenario…", max_entries=24)
def preset_run(name, policies, seed, overrides):
    return D.run_preset(name, policies, seed, **dict(overrides))


@st.cache_resource(show_spinner="Simulating late deliveries…")
def late_run():
    return D.late_delivery_demo()


@st.cache_resource(show_spinner="Replaying the log…", max_entries=4)
def replay_run(data: bytes):
    return run_on_trace(trace_from_bytes(data), ["P0", "P5", "P7"], 5.0, 1.0, 0.5, 0.14, 0.5)


def subject_header(key: str) -> None:
    title, line = D.SUBJECTS[key]
    st.subheader(title)
    st.info(line)


def friendly_table(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["policy"] = df["policy"].map(lambda p: D.POLICY_NAMES.get(D.short_name(p), p))
    df = df.rename(columns={"cost_rate": "total cost / day", "M1_compute": "compute spent",
                            "M4_exposure_integral": "exposure (request-days)", "M3_sla_violation_rate": "deadlines missed",
                            "M2_latency_max": "longest wait (days)", "M5_erasure_retrains": "retrains",
                            "M6_piggyback_rate": "erased free by refresh"}).set_index("policy")
    return df.style.format({"total cost / day": "{:.2f}", "compute spent": "{:.0f}", "exposure (request-days)": "{:.0f}",
                            "deadlines missed": "{:.1%}", "longest wait (days)": "{:.2f}", "retrains": "{:.0f}",
                            "erased free by refresh": "{:.0%}"})


def timeline_chart(res, t0: float, t1: float, upto: float, title: str, ymax: int) -> alt.LayerChart:
    tl = D.timeline(res, t0, t1)
    x = alt.X("day:Q", scale=alt.Scale(domain=[t0, t1]), title="day")
    y = alt.Y("waiting requests:Q", scale=alt.Scale(domain=[0, ymax]), title="requests waiting")
    pend = tl["pending"][tl["pending"]["day"] <= upto]
    layers = []
    rf = tl["refreshes"][tl["refreshes"]["start"] <= upto]
    if len(rf):
        rf = rf.assign(end=rf["end"].clip(upper=upto))
        layers.append(alt.Chart(rf).mark_rect(color="#2ca02c", opacity=0.22).encode(
            x=alt.X("start:Q", scale=alt.Scale(domain=[t0, t1])), x2="end:Q",
            tooltip=[alt.Tooltip("requests erased free:Q")]))
    layers.append(alt.Chart(pend).mark_area(interpolate="step-after", color="#bbbbbb", opacity=0.7).encode(x=x, y=y))
    rt = tl["retrains"][tl["retrains"]["day"] <= upto]
    if len(rt):
        layers.append(alt.Chart(rt).mark_rule(size=2.5).encode(
            x="day:Q", color=alt.Color("why:N", scale=REASON_COLORS, title="why it retrained"),
            tooltip=["day:Q", "why:N", "requests erased:Q", "shards rebuilt:Q", "cost:Q"]))
    ms = tl["missed"][tl["missed"]["day"] <= upto]
    if len(ms):
        layers.append(alt.Chart(ms).mark_point(shape="cross", color="red", size=120, filled=True).encode(
            x="day:Q", y=alt.Y("waiting requests:Q", scale=alt.Scale(domain=[0, ymax])),
            tooltip=[alt.Tooltip("day:Q", title="deadline missed on day")]))
    return alt.layer(*layers).properties(title=title, height=190)


def kpi(col, value: str, label: str, help_: str) -> None:
    col.metric(label, value, help=help_)


# ------------------------------------------------------------------------------------------------ page

st.title("When to forget")
st.caption("Deadline-aware scheduling of exact erasure retrains in streaming ML — SPA · Operations Research · Ethical AI")

tabs = st.tabs(["Overview", "Live demo", "Stream Processing", "Operations Research", "Ethical AI", "Novelty & evidence"])

# ------------------------------------------------------------------------------------------------ 1. overview
with tabs[0]:
    st.markdown("### The problem in three sentences")
    st.markdown(
        "1. People can ask a company to **delete their data**, and the law gives a deadline.\n"
        "2. If the data trained an ML model, the only exact way to forget it is to **retrain** the part of the model "
        "(shard) that saw it, which costs compute.\n"
        "3. Retraining for every request wastes compute; waiting too long keeps personal data in the model and risks "
        "the deadline. **Our controller decides when to retrain**, and reuses drift refreshes that erase data for free.")
    hyp = D.claims_evidence()
    gaps = D.mdp_gaps()
    real = load_real_summary()
    c = st.columns(4)
    kpi(c[0], "0", "deadlines missed", "Every guarded policy, every grid: 81 scenarios × 30 seeds plus sensitivity grids.")
    import json as _json
    _h = _json.loads((REPO / "paper" / "tables" / "hypotheses.json").read_text(encoding="utf-8"))["core"]
    kpi(c[1], f"{100 * -_h['O3_vs_P0']['median_rel']:.0f}%", "less compute than retrain-on-request (median)",
        "Median over the 81 core scenarios; at least 30% less in all scenarios where setup cost ≥ 5× shard cost.")
    kpi(c[2], f"{gaps['our threshold vs optimum (%)'].median():.2f}%" if len(gaps) else "–",
        "from the true optimum (median)", "Exact Markov decision model solved on 36 small settings.")
    if real:
        sv = [int(r["P5 CPU vs P0"].strip("%+-")) for r in real]
        kpi(c[3], f"{min(sv)}–{max(sv)}%", "less CPU in real retraining", "Adult, ACSIncome, Covertype; 5 seeds each.")
    pipe = REPO / "paper" / "figures" / "pipeline.png"
    if pipe.exists():
        st.columns([1, 4, 1])[1].image(str(pipe), caption="Pipeline: request log → rate estimates + drift detector → controller → "
                                    "shard retrain → ledger and report", width="stretch")
    st.markdown("### Where each course shows up")
    c = st.columns(3)
    for col, k in zip(c, ("SPA", "OR", "EAI")):
        with col.container(border=True):
            st.markdown(f"**{D.SUBJECTS[k][0]}**")
            st.write(D.SUBJECTS[k][1])
    st.caption("Honest headline: always on time, no tuning, near-optimal and auditable. Cost savings over strong "
               "online baselines are small; see *Novelty & evidence*.")

# ------------------------------------------------------------------------------------------------ 2. live demo
with tabs[1]:
    st.markdown("### Pick a situation and press **Play**")
    name = st.segmented_control("Scenario", list(D.PRESETS), default="Burst of requests", key="preset") or "Burst of requests"
    st.write(D.PRESETS[name]["story"])
    with st.expander("Advanced settings"):
        a = st.columns(5)
        seed = a[0].number_input("Seed", 0, 999, D.PRESETS[name]["seed"], key=f"seed-{name}")
        h = a[1].select_slider("Exposure weight h", [0.15, 0.5, 1.5], value=0.5, key="h")
        c_a = a[2].select_slider("Setup cost c_a", [0.5, 5.0, 50.0], value=5.0, key="ca")
        S = a[3].select_slider("Shards S", [5, 10, 20, 50], value=20, key="S")
        add7 = a[4].checkbox("Also show Greedy-D", key="p7")
    pols = ("P0", "P5", "P7") if add7 else ("P0", "P5")
    out = preset_run(name, pols, int(seed), (("h", h), ("c_a", c_a), ("S", S)))
    res_by = {D.short_name(k): v for k, v in out["results"].items()}
    for line in D.plain_summary(out["results"]):
        st.markdown(f"- {line}")

    span = st.slider("Days shown", 7, 60, 21, 7, key="span")
    t0, t1 = 0.0, float(span)
    ymax = max(int(D.timeline(r, t0, t1)["pending"]["waiting requests"].max()) for r, _ in res_by.values()) + 2
    b = st.columns([1, 4])
    play = b[0].button("▶ Play", type="primary", key="play")
    upto = b[1].slider("Time", t0, t1, t1, 0.5, key="upto")
    slots = {}
    for p in pols:
        st.markdown(f"##### {D.POLICY_NAMES[p]}")
        slots[p] = (st.empty(), st.empty())

    def draw(t: float) -> None:
        for p in pols:
            r, _ = res_by[p]
            cnt = D.counters(r, t)
            m_slot, c_slot = slots[p]
            with m_slot.container():
                mc = st.columns(5)
                mc[0].metric("compute spent", f"{cnt['compute spent']:.0f}")
                mc[1].metric("retrains", cnt["retrains"])
                mc[2].metric("requests erased", cnt["requests erased"])
                mc[3].metric("erased free by refresh", cnt["erased free by refresh"])
                mc[4].metric("deadlines missed", cnt["deadlines missed"])
            c_slot.altair_chart(timeline_chart(r, t0, t1, t, "", ymax), width="stretch")

    if play:
        for t in [t0 + i * (t1 - t0) / 40 for i in range(41)]:
            draw(t)
            time.sleep(0.12)
    else:
        draw(upto)
    st.caption("Grey area: requests waiting to be erased. Vertical lines: a retrain (colour = why). "
               "Green band: a drift refresh, which erases everything waiting for free. Red cross: a missed deadline.")

    st.markdown("#### Why did our method retrain here?")
    ours = res_by["P5"][0]
    ers = [b for b in D.erasure_retrains(ours) if t0 <= b.start <= t1]
    if ers:
        pick = st.selectbox("Pick a retrain", range(len(ers)), key="why",
                            format_func=lambda i: f"day {ers[i].start:.2f} — {D.REASON_TEXT.get(ers[i].reason, ers[i].reason)}")
        st.success(D.explain_retrain(ours, ers[pick]))
    with st.expander("Full numbers for this scenario"):
        st.dataframe(friendly_table(out["rows"]), width="stretch")

# ------------------------------------------------------------------------------------------------ 3. SPA
with tabs[2]:
    subject_header("SPA")
    st.markdown("#### 1 · Event time vs arrival time")
    L = late_run()
    dl = L["delays"]
    st.write(f"In this stream **{100 * (dl['delay (days)'] > 0).mean():.0f}%** of requests reach the controller late. "
             "The legal clock starts when the user *files* the request (event time), not when we see it, so the "
             "controller schedules on event time.")
    st.altair_chart(alt.Chart(dl).mark_circle(size=22, opacity=0.6).encode(
        x="filed (event time):Q", y=alt.Y("delay (days):Q", title="delivery delay (days)"),
        color=alt.Color("delay (days):Q", scale=alt.Scale(scheme="oranges")),
        tooltip=["filed (event time):Q", "seen (arrival time):Q", "delay (days):Q", "deadline (days):Q"]
    ).properties(height=220), width="stretch")
    st.caption("Each dot is a request: how many days after filing it reached the controller (0 = on time).")
    lr = {D.short_name(k): m for k, (r, m) in L["results"].items()}
    c = st.columns(3)
    c[0].metric("arrived too late for anyone", f"{100 * lr['P5']['M3_late_arrival_rate']:.1f}%",
                help="Seen after deadline − ρ: no policy can meet these; reported separately, not counted as misses.")
    c[1].metric("missed — retrain on request", f"{100 * lr['P0']['M3_sla_violation_rate']:.1f}%")
    c[2].metric("missed — our method", f"{100 * lr['P5']['M3_sla_violation_rate']:.1f}%")

    st.markdown("#### 2 · Bursty arrivals and the sliding-window rate estimate")
    burst = preset_run("Burst of requests", ("P5",), D.PRESETS["Burst of requests"]["seed"], ())
    tr = burst["trace"]
    arr = pd.DataFrame({"day": [r.t_seen for r in tr.requests if r.t_seen <= 60]})
    st.altair_chart(alt.Chart(arr).mark_bar(color="#1f77b4").encode(
        x=alt.X("day:Q", bin=alt.Bin(step=0.5), title="day (half-day bins)"), y=alt.Y("count():Q", title="requests")
    ).properties(height=200), width="stretch")
    st.caption("The controller estimates the request rate over the last 0.5 days (chosen on tuning seeds) and "
               "recomputes the best batch size as the rate changes.")

    st.markdown("#### 3 · Replay a recorded log")
    up = st.file_uploader("Request log (.jsonl, format of erasure.stream.replay)", type=["jsonl"], key="up")
    data = up.getvalue() if up is not None else (SAMPLE_LOG.read_bytes() if SAMPLE_LOG.exists() else None)
    if data is not None:
        try:
            rp = replay_run(data)
            st.caption(f"{'Uploaded log' if up else 'Bundled sample log'}: {len(rp['trace'].requests)} requests, "
                       f"{len(rp['trace'].refresh_starts)} refreshes. Same controller code, processing the log event by event.")
            st.dataframe(friendly_table(rp["rows"]), width="stretch")
        except (ValueError, KeyError) as e:
            st.error(f"Could not replay this log: {e}")

    st.markdown("#### 4 · Drift detection on real data (ADWIN)")
    if real:
        st.dataframe(pd.DataFrame(real)[["dataset", "learner", "refreshes/seed"]], hide_index=True, width="stretch")
        st.caption("ADWIN watches the deployed model's prequential error; each detection triggers a full refresh, "
                   "which also erases every pending request.")

    st.markdown("#### 5 · Is the controller fast enough for a stream?")
    tp = D.load_throughput()
    if len(tp):
        st.dataframe(tp, hide_index=True, width="stretch")
        st.caption("Decision times are microseconds; one shard retrain takes seconds, so the controller adds no "
                   "meaningful delay.")

# ------------------------------------------------------------------------------------------------ 4. OR
with tabs[3]:
    subject_header("OR")
    st.markdown("#### 1 · The cost of waiting for k requests (move the sliders)")
    c = st.columns(5)
    lam = c[0].slider("Requests per day λ", 0.5, 20.0, 2.0, 0.5, key="or_lam")
    oca = c[1].slider("Setup cost c_a", 0.5, 50.0, 5.0, 0.5, key="or_ca")
    oh = c[2].slider("Exposure weight h", 0.05, 5.0, 0.5, 0.05, key="or_h")
    omu = c[3].slider("Refreshes per day μ", 0.0, 1.0, 0.3, 0.05, key="or_mu")
    odelta = c[4].slider("Deadline Δ (days)", 1.0, 30.0, 7.0, 1.0, key="or_d")
    cc = D.cost_curve(20, lam, oh, oca, 1.0, odelta, 0.02 * odelta, omu)
    bk = D.best_k(cc)
    line = alt.Chart(cc).mark_line().encode(x="batch size k:Q", y=alt.Y("cost per day:Q", scale=alt.Scale(zero=False)),
                                            color=alt.Color("model:N", title=None))
    pts = alt.Chart(bk).mark_point(size=120, filled=True).encode(x="batch size k:Q", y="cost per day:Q", color="model:N",
                                                                 tooltip=["model:N", "batch size k:Q", "cost per day:Q"])
    st.altair_chart((line + pts).properties(height=280), width="stretch")
    st.write("Best batch size: " + " · ".join(f"**{r['model']}: k* = {int(r['batch size k'])}**" for _, r in bk.iterrows()))
    st.caption("Exact renewal-reward formula (paper, Proposition 2). Refreshes make larger batches worthwhile; the "
               "deadline caps how long a batch may wait.")

    st.markdown("#### 2 · How close is our rule to the true optimum?")
    if len(gaps):
        g = gaps.rename(columns={"our threshold vs optimum (%)": "our threshold",
                                 "refresh-unaware threshold vs optimum (%)": "ignoring refreshes"}) \
            .melt(id_vars="setting", var_name="rule", value_name="gap (%)")
        st.altair_chart(alt.Chart(g).mark_bar().encode(
            x=alt.X("setting:N", sort=None, axis=alt.Axis(labels=False, title="36 settings")),
            y=alt.Y("gap (%):Q", scale=alt.Scale(type="symlog")), color=alt.Color("rule:N", title=None),
            xOffset="rule:N", tooltip=["setting:N", "rule:N", alt.Tooltip("gap (%):Q", format=".2f")]
        ).properties(height=240), width="stretch")
        st.write(f"Our threshold: median **{gaps['our threshold vs optimum (%)'].median():.2f}%** above the optimum "
                 f"(worst {gaps['our threshold vs optimum (%)'].max():.1f}%). Ignoring refreshes: up to "
                 f"{gaps['refresh-unaware threshold vs optimum (%)'].max():.0f}% worse.")

    st.markdown("#### 3 · Against a schedule that knows the future")
    rd = D.ratio_distribution()
    if len(rd):
        st.dataframe(rd, hide_index=True, width="stretch")
        st.caption("Cost ÷ offline optimum (computed with hindsight; 1.0 = perfect). The offline value is a lower "
                   "bound, so true ratios are at most these.")

    st.markdown("#### 4 · Compute vs privacy trade-off")
    pp = D.pareto_points()
    if len(pp):
        st.altair_chart(alt.Chart(pp).mark_line(point=True).encode(
            x=alt.X("exposure (request-days):Q", scale=alt.Scale(type="log")),
            y=alt.Y("erasure compute:Q", scale=alt.Scale(type="log")), color=alt.Color("policy:N", title=None),
            tooltip=["policy:N", "h:Q", "erasure compute:Q", "exposure (request-days):Q"]
        ).properties(height=280), width="stretch")
        st.caption("Each point is one value of the exposure weight h (0.05 → 5). Lower-left is better on both.")

    st.markdown("#### 5 · What if the rate estimate is wrong?")
    rb = D.robustness_curve()
    if len(rb):
        st.altair_chart(alt.Chart(rb).mark_line(point=True).encode(
            x="rate estimate ÷ true rate:Q", y="cost change (%):Q").properties(height=200), width="stretch")

    st.markdown("#### 6 · Worst case (honest)")
    aw = D.adversarial_worst()
    if len(aw):
        st.dataframe(aw.pivot(index="policy", columns="refreshes", values="worst ratio found").round(2), width="stretch")
        st.warning("A burst of requests just before a free refresh can fool our count trigger (worst ratio found "
                   "4.15). We claim no worst-case guarantee; the paper states this limitation.")

# ------------------------------------------------------------------------------------------------ 5. Ethical AI
with tabs[4]:
    subject_header("EAI")
    urgent = preset_run("Urgent deadlines", ("P0", "P5"), D.PRESETS["Urgent deadlines"]["seed"], ())
    ur = {D.short_name(k): v for k, v in urgent["results"].items()}
    st.markdown("#### 1 · Deadlines are honoured, by construction")
    c = st.columns(2)
    c[0].metric("missed — retrain on request", f"{100 * ur['P0'][1]['M3_sla_violation_rate']:.1f}%")
    c[1].metric("missed — our method (deadline guard)", f"{100 * ur['P5'][1]['M3_sla_violation_rate']:.1f}%")
    st.caption("Scenario: 30% of requests have a 1-day deadline. Retraining immediately is not automatically safe: "
               "its queue backs up during bursts. The guard retrains early enough that no deadline can be missed.")

    st.markdown("#### 2 · Tamper-evident ledger")
    res5 = ur["P5"][0]
    led = res5.ledger
    st.write(f"{len(led)} entries. Each entry stores the SHA-256 hash of the previous one, so changing any past "
             "record breaks the chain from that point on.")
    c = st.columns([2, 2, 1])
    start = c[0].number_input("Show entries from #", 0, max(len(led) - 6, 0), 0, key="led_start")
    target = c[1].number_input("Entry to tamper with", 0, len(led) - 1, int(start) + 2, key="led_t")
    if c[2].button("Tamper", key="led_btn"):
        st.session_state["tampered"] = int(target)
    if c[2].button("Reset", key="led_reset"):
        st.session_state.pop("tampered", None)
    shown = D.tampered_copy(led, st.session_state["tampered"]) if "tampered" in st.session_state else led
    ok, bad = shown.verify()
    blocks = D.ledger_blocks(shown, int(start), 6)
    cols = st.columns(len(blocks))
    for col, bl in zip(cols, blocks):
        colour = {"ok": "green", "altered": "red", "after break": "orange"}[bl["state"]]
        with col.container(border=True):
            st.markdown(f":{colour}[**#{bl['seq']} · {bl['state']}**]")
            st.caption(f"day {bl['day']:.2f} · request {bl['request']}")
            st.write(bl["event"])
            st.code(f"prev {bl['prev']}\nhash {bl['hash']}", language=None)
    (st.success if ok else st.error)(f"Chain verified: {ok}" + ("" if ok else f" — breaks at entry #{bad}"))

    st.markdown("#### 3 · Compliance report for this run")
    m5 = ur["P5"][1]
    c = st.columns([3, 1])
    c[0].markdown(report_markdown(res5, m5, urgent["h"]))
    c[1].download_button("Report (JSON)", report_json(res5, m5, urgent["h"]), "P5_report.json", "application/json")
    c[1].download_button("Ledger (JSONL)", ledger_jsonl(res5), "P5_ledger.jsonl", "application/jsonl")

    st.markdown("#### 4 · Energy (measured CPU time, real retraining)")
    en = D.energy_rows()
    if len(en):
        st.altair_chart(alt.Chart(en).mark_bar().encode(
            x=alt.X("run:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="policy:N",
            y=alt.Y("CPU vs retrain-on-request (%):Q", title="erasure CPU, % of retrain-on-request"),
            color=alt.Color("policy:N", title=None, legend=alt.Legend(orient="bottom", columns=3)),
            tooltip=["run:N", "policy:N", alt.Tooltip("erasure CPU-seconds:Q", format=".1f"),
                     alt.Tooltip("CPU vs retrain-on-request (%):Q", format=".0f")]
        ).properties(height=300), width="stretch")
        st.caption("Batching cuts retraining CPU, and so energy, by 70–97% vs retraining on every request. "
                   "Waiting until the deadline uses even less CPU but keeps data in the model longest.")

    st.markdown("#### 5 · Limits we state openly")
    st.markdown("- Exact unlearning covers the **deployed model only**: not backups, logs, caches, derived data or "
                "predictions already released.\n"
                "- The deadline Δ is a policy choice **derived from** the law (GDPR Art. 17 \"without undue delay\"), "
                "not the law itself.\n"
                "- The exposure weight h is a **value judgement**, so results are shown across a range of h.\n"
                "- Batching keeps data in the model longer than immediate erasure; the guard bounds that delay by Δ.")

# ------------------------------------------------------------------------------------------------ 6. novelty
with tabs[5]:
    st.markdown("### Our claim")
    st.success(D.NOVELTY_CLAIM)
    st.markdown("#### 1 · Feature comparison with the closest work")
    nt = D.novelty_table()

    def _cell(v):
        return {"✓": "background-color:#d4edda", "✗": "background-color:#f8d7da",
                "partial": "background-color:#fff3cd", "?": "background-color:#fff3cd"}.get(v, "")

    st.dataframe(nt.style.map(_cell, subset=D.NOVELTY_FEATURES), hide_index=True, width="stretch")
    st.caption("Transcribed from docs/related_work_matrix.md. Evidence: 'abstract' means only the abstract was read; "
               "those rows must be checked against the full papers before submission. The column no prior work "
               "covers is **drift refresh = free erasure** combined with a hard deadline and an optimality analysis.")
    st.markdown("#### 2 · What we do **not** claim")
    st.markdown("\n".join(f"- {x}" for x in D.NOT_CLAIMED))
    st.markdown("#### 3 · Every claim and its evidence")
    ce = D.claims_evidence()

    def _status(v):
        return "color:#1e7e34;font-weight:600" if v.startswith("supported") else "color:#b45309;font-weight:600"

    st.dataframe(ce.style.map(_status, subset=["status"]), hide_index=True, width="stretch")
    st.markdown("#### 4 · What still stands between this and a Q1 paper")
    st.markdown("- Read the three closest papers in full (Wu et al. 2026, MADLM, FELEMN) and confirm the matrix.\n"
                "- Prove the structural conjecture (optimal policy = threshold that falls with age) — the main theory gap.\n"
                "- Decide on the worst-case weakness: keep it as a stated limitation, or gate the count trigger and re-run.\n"
                "- Real deletion-request traces would strengthen external validity (none are public).")
