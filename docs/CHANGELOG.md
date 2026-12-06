# Changelog

## 2026-12-06 — Phase 0 (novelty audit)
- Added `PROJECT_SPEC.md`, `CLAUDE.md` to the repo.
- `docs/decisions.md`: D1–D6 (executor capacity, refresh semantics, event-time deadlines, k* wording, Python, streaming scope).
- `docs/related_work_matrix.md`: 39 works, evidence-graded.
- `docs/novelty_audit.md`: per-claim verdict. Key findings: cost model = Joint Replenishment Problem; closest unlearning paper = Wu et al. IEEE TNSE 2026 (deletion scheduling under deadline); C3 (free refresh events) is the strongest novelty, with opportunity-based maintenance as the OR analogue.
- `paper/refs.bib`: 38 entries, one per retrieved paper (blog and Q&A sources excluded).
- `tools/lit_search/`: reproducible search scripts.
- **Next / [GOAT]:** novelty sentence, OR-vs-systems framing, drop C-1 in favour of structural theorem T1.
