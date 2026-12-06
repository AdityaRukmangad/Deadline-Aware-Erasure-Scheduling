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

## 2026-12-06 — Phase 0 closed (CC side) + Phase 1 step 1
- SISA forward-citation sweep completed (all 1,854 citers). New overlap: **MADLM** (Guo, Su, Li, Comput. J. 2025) — RL-scheduled postponement of unlearning combined with continual-learning updates; closest to C3. Added as A10.
- Theory check resolved: Multi-Level Aggregation (Bienkowski et al., ESA 2016) covers JRP with arbitrary waiting costs incl. deadlines ⇒ O(1)-competitiveness of our problem without free events is known. C-1 must not be claimed.
- `theory/cost_model.py`: D(k), g(k), exact k* (exhaustive, assumption-free, bound k ≤ 1 + 2λ(c_a+c_s)/h; capped only when h = 0), closed form (None when h ≤ λc_s/S).
- Tests: worked check (g(1..8), k*=7, 61%, closed form 7.07) reproduced; P1 convexity holds on all 324 grid combos (real and integer second differences); exact k* = brute force on 200 random cases. 415 tests pass.
- Correction to an earlier note: a finite k* exists whenever h > 0; h ≤ λc_s/S only invalidates the closed form.

## 2026-12-06 — Phase 1 step 2 (simulator, baselines, metrics)
- Decisions D7 (separate refresh pipeline), D8 (fixed ρ), D9 (P0 one shard per retrain; late-arrival rule). D2 clarified: a refresh only takes requests it finishes before their deadline (bug found by the P3 guarantee test: refreshes were removing requests from the guard's view).
- `stream/`: event-time model (event vs seen time), keyed pending store, discrete-event engine (capacity-1 executor, refresh pipeline, policy wake-ups), JSONL replay log (round-trip reproduces results exactly).
- `traces/`: Poisson, 2-state MMPP normalised to the same mean rate, uniform/Zipf targets, deadline tiers, late delivery, Poisson refreshes; independent RNG stream per component; cool-down arrivals past the horizon.
- `policies/`: interface + P0–P4. `metrics/`: M1–M6 (+ cost rate, refresh sunk cost, ledger completeness), scored on [0, horizon]. `ledger/`: v1 append-only lifecycle log with reason codes.
- `run_grid`: paired design (all policies on the same trace per seed) → metrics.csv + summary.csv. Example config (30 seeds) runs in ~1 s.
- Checks: P3 meets every deadline on 20 random Poisson/MMPP traces with two deadline tiers and refreshes; simulated P2(k) cost rate matches g(k) within 3% (k = 1, 3, 7, 12); P0 ≈ g(1). 462 tests pass.
- Deferred to Phase 3 (needs real training): sharded SISA model and M9 erasure correctness.
