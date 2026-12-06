"""Streamlit demo: `streamlit run app/streamlit_app.py` (needs requirements-demo.txt)."""

import pandas as pd
import streamlit as st

from erasure.demo import DEMO_POLICIES, make_spec, pending_timeline, report_markdown, run_demo, tamper

st.set_page_config(page_title="Deadline-aware erasure scheduling", layout="wide")
st.title("Deadline-aware erasure scheduling — demo")
st.caption("Simulation mode. Every policy runs on the same request trace. Units: days; costs in model units.")

with st.sidebar:
    st.header("Scenario")
    lam_delta = st.select_slider("Requests per deadline window (λΔ)", [5, 20, 50, 200, 500], value=50)
    delta = st.select_slider("Deadline Δ (days)", [1.0, 7.0, 30.0], value=7.0)
    arrival = st.selectbox("Arrivals", ["poisson", "mmpp5", "mmpp20"], index=1)
    refresh = st.select_slider("Drift refreshes per Δ", [0.0, 0.3, 1.0, 2.0], value=0.3)
    tiers = st.selectbox("Deadline tiers", ["single", "two"])
    c_a = st.select_slider("Setup cost c_a (c_s = 1)", [0.5, 5.0, 50.0], value=5.0)
    h = st.select_slider("Exposure weight h (normative)", [0.05, 0.15, 0.5, 1.5, 5.0], value=0.5)
    S = st.select_slider("Shards S", [5, 10, 20, 50], value=20)
    seed = st.number_input("Seed", 0, 10_000, 1)
    pols = st.multiselect("Policies", DEMO_POLICIES, default=DEMO_POLICIES)

spec = make_spec(lam_delta, delta, arrival, refresh, c_a, h, S, tiers, pols)
out = run_demo(spec, int(seed))
df = pd.DataFrame(out["rows"]).set_index("policy")
st.subheader("Results")
st.dataframe(df.style.format("{:.3f}"), use_container_width=True)

st.subheader("Pending requests over time")
pick = st.selectbox("Policy", list(out["results"]))
res, m = out["results"][pick]
ts, pending = pending_timeline(res)
st.line_chart(pd.DataFrame({"pending requests": pending}, index=pd.Index(ts, name="day")))

col1, col2 = st.columns(2)
with col1:
    st.subheader("Compliance report")
    st.markdown(report_markdown(res, m, spec.h))
with col2:
    st.subheader("Tamper-evident ledger")
    ok, _ = res.ledger.verify()
    st.write(f"{len(res.ledger)} entries · chain verified: **{ok}** · head `{res.ledger.head[:16]}…`")
    idx = st.number_input("Alter entry #", 0, max(len(res.ledger) - 1, 0), min(10, max(len(res.ledger) - 1, 0)))
    if st.button("Tamper with this entry"):
        ok2, bad = tamper(res, int(idx)).verify()
        st.error(f"Chain verified: {ok2} — first broken entry: {bad}")
