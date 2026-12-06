# Deadline-Aware Erasure Scheduling

Research code for *Deadline-Aware Co-Scheduling of Erasure Requests and Drift-Triggered Retraining in Streaming ML*.
Source of truth: [`PROJECT_SPEC.md`](PROJECT_SPEC.md). Decisions: [`docs/decisions.md`](docs/decisions.md). Novelty audit: [`docs/novelty_audit.md`](docs/novelty_audit.md).

## Setup (Python >= 3.11)
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
```

## Commands
```bash
.venv/bin/pytest
.venv/bin/python -m erasure.experiments.run_grid --config configs/example.yaml
```
Each run writes `results/<name>/<timestamp>-<commit>/` with the resolved `config.yaml`, `meta.json` (git commit, dirty flag, package versions) and `seeds.json` (disjoint tuning/evaluation seeds).

## Layout
`src/erasure/{stream,models,policies,theory,traces,data,ledger,metrics,experiments,viz,utils}` — see spec §6.
