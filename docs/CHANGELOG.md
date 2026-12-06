# Changelog

## 2026-12-06 — Phase 0 (novelty audit)
- Added `PROJECT_SPEC.md`, `CLAUDE.md` to the repo.
- `docs/decisions.md`: D1–D6 (executor capacity, refresh semantics, event-time deadlines, k* wording, Python, streaming scope).
- `docs/related_work_matrix.md`: 39 works, evidence-graded.
- `docs/novelty_audit.md`: per-claim verdict. Key findings: cost model = Joint Replenishment Problem; closest unlearning paper = Wu et al. IEEE TNSE 2026 (deletion scheduling under deadline); C3 (free refresh events) is the strongest novelty, with opportunity-based maintenance as the OR analogue.
- `paper/refs.bib`: 38 entries, one per retrieved paper (blog and Q&A sources excluded).
- `tools/lit_search/`: reproducible search scripts.
- **Next / [GOAT]:** novelty sentence, OR-vs-systems framing, drop C-1 in favour of structural theorem T1.

## 2026-12-06 — Phase 0 (scaffold)
- Package layout `src/erasure/` per spec §6; `pyproject.toml` (Python >= 3.11), pinned `requirements.txt` (numpy 2.4.4, scipy 1.17.1, pyyaml 6.0.4, pytest 9.2.0 — newest supporting both 3.11 and 3.13; numpy 2.5 / scipy 1.18 dropped 3.11).
- `utils/seeding.py`: named independent RNG streams (adding a stream does not shift others); disjoint tune/eval seed sets.
- `utils/provenance.py` + `config.py`: strict YAML config (unknown keys are errors); every run saves config, git commit, dirty flag, package versions, seeds.
- `experiments/run_grid.py` smoke entry point; `configs/example.yaml`.
- 22 tests pass (`pytest`) on Python 3.13.
- **Next:** Phase 1 — `theory/` (D(k), g(k), exact k*, worked-check + convexity tests), then the event engine.
