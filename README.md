# Deadline-Aware Erasure Scheduling

Research code for *When to Forget: Deadline-Aware Scheduling of Exact Erasure Retrains with Drift Refreshes as Free Service Opportunities* (working title).

A sharded (SISA-style) model must honour erasure requests before a hard deadline Δ. Retraining per request wastes compute; batching keeps data exposed and risks the deadline; drift-triggered refreshes erase pending requests for free. This repo contains the scheduling layer, its analysis, a simulator, a real-training harness, a tamper-evident erasure ledger, the experiments and the paper draft.

- Source of truth: [`PROJECT_SPEC.md`](PROJECT_SPEC.md) (amendments in §14) · decisions: [`docs/decisions.md`](docs/decisions.md) · changelog: [`docs/CHANGELOG.md`](docs/CHANGELOG.md)
- Novelty audit: [`docs/novelty_audit.md`](docs/novelty_audit.md), [`docs/related_work_matrix.md`](docs/related_work_matrix.md)
- Results: [`docs/phase4_results.md`](docs/phase4_results.md), tables in [`paper/tables/`](paper/tables), figures in [`paper/figures/`](paper/figures), raw per-seed rows in [`results_archive/`](results_archive)
- Paper draft: [`paper/main.tex`](paper/main.tex) → `paper/main.pdf` (boxed sections are drafts for the author to verify)

[![tests](https://github.com/AdityaRukmangad/Deadline-Aware-Erasure-Scheduling/actions/workflows/tests.yml/badge.svg)](https://github.com/AdityaRukmangad/Deadline-Aware-Erasure-Scheduling/actions/workflows/tests.yml)

## MVP quickstart
```bash
make setup-demo     # venv + pinned dependencies + demo extras
make demo           # opens the app at http://localhost:8501
make test           # full test suite
```
The dashboard (`app/streamlit_app.py`) has six tabs — screenshots in [`docs/mvp/`](docs/mvp):
1. **Overview** — the problem in three sentences, four headline numbers, pipeline, and where each course (SPA, OR, Ethical AI) shows up.
2. **Live demo** — four one-click scenarios (calm day, burst, drift refresh, urgent deadlines); retrain-on-request vs our method on the same stream as animated timelines (Play), running counters, and a plain-English reason for every retrain.
3. **Stream Processing** — event time vs arrival time with late deliveries, bursty arrivals, replay of an uploaded or bundled log, ADWIN drift detections on real data, controller throughput.
4. **Operations Research** — interactive cost-of-batching curve with k*, gap to the exact MDP optimum, ratio to the offline optimum, compute–exposure trade-off over h, robustness to rate errors, worst case found.
5. **Ethical AI** — deadline compliance, hash-chained ledger drawn as blocks with a tamper demo, compliance report with downloads, measured CPU (energy), stated limits.
6. **Novelty & evidence** — feature matrix against the closest work (with evidence level), what we do not claim, and every claim mapped to its measured evidence, including unsupported ones.

Numbers come from live simulation (scenarios) or archived result files; logic lives in `src/erasure/dashboard.py` (tested in `tests/test_dashboard.py`).

## Setup (Python ≥ 3.11)
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
```
Demo extras: `.venv/bin/pip install -r requirements-demo.txt`.

## Reproduce
```bash
.venv/bin/pytest -q                                                     # all tests
.venv/bin/python -m erasure.experiments.grid --config configs/phase4_core.yaml --workers 4
.venv/bin/python -m erasure.experiments.grid --config configs/phase4_tune_lam_window.yaml --seed-set tune   # λ̂ window (tuning seeds only)
.venv/bin/python -m erasure.experiments.analyze --core <dir> --sens <dir> --pareto <dir> --robust <dir> --tiers <dir> --practice <dir> --out paper
.venv/bin/python -m erasure.experiments.real_harness --config configs/real_adult_calib_lr.yaml   # real SISA retraining
.venv/bin/python -m erasure.experiments.real_summary --out results_archive/real/summary.json <run dirs>
.venv/bin/python -m erasure.experiments.throughput --out results_archive/m11                      # M11
.venv/bin/python -m erasure.viz.paper_numbers --hyp paper/tables/hypotheses.json --real results_archive/real/summary.json --m11 results_archive/m11/throughput/throughput.json
cd paper && latexmk -pdf main.tex
streamlit run app/streamlit_app.py                                      # demo
```
Every run directory stores the resolved config, git commit, dirty flag, package versions and seeds.

## Layout
| Path | Contents |
|---|---|
| `src/erasure/theory/` | D(k), g(k), exact k*, renewal-reward closed form, offline MILP/LP benchmark, adversarial search |
| `src/erasure/stream/` | event-time engine, pending store, estimators, replay log, ADWIN refreshes |
| `src/erasure/policies/` | P0–P9 (baselines, proposed P5/P6, Greedy-D, MLAP OnlTree) |
| `src/erasure/models/` | SISA ensemble, retrain pipeline (load/fit/validate/deploy, timed) |
| `src/erasure/ledger/` | hash-chained ledger, compliance report (E1–E4) |
| `src/erasure/experiments/` | runners, grids, statistics, analysis, real-training harness |
| `src/erasure/viz/` | figure style, pipeline diagram, paper number generator |
| `app/` | Streamlit demo |
