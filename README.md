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
The app (`app/streamlit_app.py`) has five tabs — screenshots in [`docs/mvp/`](docs/mvp):
1. **Simulate** — pick load, deadline, arrival pattern, refresh rate, deadline tiers, costs, h, shards and policies; compare cost, compute, exposure, missed deadlines, retrains and piggyback rate on the same trace; inspect a policy's pending-request timeline, compliance report (download JSON) and hash-chained ledger (download JSONL; tamper demo).
2. **Replay a log** — upload an event-time JSON Lines request log (or use the bundled `app/sample_trace.jsonl`) and run the policies on it as a streaming operator.
3. **Experiment results** — key results of the 30-seed simulation study and figures (read from `paper/`).
4. **Real training** — real SISA retraining results on Adult, ACSIncome and Covertype (read from `results_archive/real/`) and a sample compliance report.
5. **How it works** — pipeline and decision rule.

Everything in tabs 3–4 is read from archived results; nothing slow runs in the browser.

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
