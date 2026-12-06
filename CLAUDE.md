# Erasure Scheduling — project memory for Claude Code

Research project for Goat (CSE-DS, RVCE). Combined course project (Stream Processing & Analytics + Operations Research + Ethical AI) aimed at a Q1/Q2 journal paper.

**Topic:** Deadline-Aware Co-Scheduling of Erasure Requests and Drift-Triggered Retraining in Streaming ML.
**One line:** decide *when* to retrain a sharded (SISA-style) model so every deletion request is honoured before a hard deadline Δ, at minimum retraining compute plus exposure time — and reuse drift-triggered refresh retrains to erase pending requests for free.

@PROJECT_SPEC.md

## How to work with Goat (standing rules)
- **Approach first, code second.** For any non-trivial task: state the approach in a few bullets, wait for approval, then write code. Small changes: describe the edit, don't paste whole files.
- Clear every doubt *before* writing code. When debugging: root cause first, then a targeted fix.
- **Be concise.** Bullets, key details, plain language. No repeated or unrequested code.
- **Not a yes-man.** If a request is weaker than an alternative, say why and push back once with reasoning; then follow Goat's decision.
- **Split the work.** You take mechanical/repetitive tasks (tagged `[CC]` in the spec). Items tagged `[GOAT]` need Goat's thinking — prepare the options and trade-offs, don't decide them silently.
- When reviewing existing code, read **every** file and map the interconnections before suggesting changes.

## Hard rules for this repo
- Scope guard: this project is a **scheduling layer**. Do NOT invent a new unlearning algorithm or drift detector. Use SISA-style exact unlearning and River's ADWIN.
- Not fairness-framed. Don't add fairness metrics or framing.
- **Never invent citations, numbers or legal text.** Anything unconfirmed stays tagged `[VERIFY]` until checked against the source. Report results as measured, including negative ones.
- Every experiment is reproducible: seeded RNG (`numpy.random.Generator`), config in `configs/*.yaml`, git commit hash saved with results. No hidden global state.
- Units: time in days; Δ, ρ, λ in those units; compute in "sample-passes" (plus CPU seconds when real training).
- Tests first for anything the paper's claims rest on: cost model, DP optimum, erasure correctness (M9), metric definitions.
- Add a dependency only after telling Goat why. Python 3.11; pin versions in `requirements.txt`.
- Keep `PROJECT_SPEC.md` as the source of truth; if code and spec disagree, flag it and ask which is right.

## Commands (fill in as the repo grows)
- Setup: `python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .`
- Tests: `pytest -q`
- Sim grid: `python -m erasure.experiments.run_grid --config configs/<name>.yaml`
- Demo: `streamlit run app/streamlit_app.py` (needs `requirements-demo.txt`)
- Grids: `python -m erasure.experiments.grid --config configs/phase4_<name>.yaml --workers 4` · analysis: `python -m erasure.experiments.analyze ...` (see README)
- Real training: `python -m erasure.experiments.real_harness --config configs/real_<name>.yaml` (run alone: CPU timing)
- Paper numbers: `python -m erasure.viz.paper_numbers ...` then `cd paper && latexmk -pdf main.tex`

## First action in a new session
Read `PROJECT_SPEC.md` §0 and §11 (task board), summarise the next 3 `[CC]` tasks and any blocking `[GOAT]` decisions in ≤10 bullets, and wait for approval before coding.
