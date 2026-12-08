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

## 2026-12-06 — Phase 2 part 1 (estimators, P5–P8, renewal model)
- `stream/estimators.py`: sliding-window λ̂ (7 d) and μ̂ (60 d) with prior pseudo-observation; `lam_bias` knob for M12. Updated on seen time; live outside policies.
- `policies/proposed.py`: P5 (exact k*(λ̂) + guard), P6 (+ hold if 1−exp(−μ̂ s) ≥ θ, s = earliest deadline − ρ_R − now; self-wakes when the hold expires), P7 Greedy-D (exposure accrued ≥ c_a + c_s·|shards|; new reason code `exposure-balance`), FixedKGuard; P8 = best FixedKGuard k in hindsight per trace (runner-level oracle).
- `theory/renewal.py`: numerical renewal-reward cost rate of the (k, T, μ) policy (spec P2; derivation is Goat's). Reduces to g(k) when T = ∞, μ = 0. **M10: matches simulation within 3% on 5 settings (unbiased over 8 seeds: +0.05%, −0.23%, SD 0.7%).**
- M11: µs per policy decision (0.1–3 µs in pilot).
- Tests: every guarded policy (P5, P6 θ∈{0.5,0.9}, P7, FixedKGuard) meets every deadline on 6 MMPP/Zipf/two-tier traces with refreshes.
- **Pilot finding (10 seeds, refresh ≈ 2 per Δ; not a paper result):** P5 ≈ P6 (3.45/day) lose to P3 (3.24), P7 (3.24), P8 (3.12). Cause: g(k) ignores refreshes and the deadline cap (renewal-optimal k = 13 at μ = 0.3 vs 7; P8's hindsight k = 13.7), and θ = 0.9 almost never holds (hold prob ≈ 0.65 at a typical trigger). Proposed fix pending Goat's decision.
- Not yet built (blocked on decisions): P*, M7, adversarial search, P9.

## 2026-12-06 — Phase 2 part 2 (D10–D12: refresh-aware k*, P*, M7, adversarial search, P9, tuning)
- `theory/renewal.py`: closed-form renewal curve (incomplete-gamma sums; matches quadrature to 1e-14; 0.1–0.4 ms per k* search). D10: P5/P6 use renewal-optimal k*(λ̂, μ̂, Δ − 2ρ); `k_rule: static` keeps the g(k) rule for ablation.
- Finding: with the refresh-aware k*, P6's hold rule adds nothing (P6 = P5 at every θ tried); the refresh benefit now lives in k*.
- Tuning: per-policy `tune:` grids, chosen on tuning seeds only (lowest cost among violation-free combos); written to tuning.json.
- `theory/offline.py`: P* MILP (scipy HiGHS) + LP lower bound, no capacity (D11). Equals brute force on 40+60 random tiny traces; 960 requests in 1.5 s; LP equalled MILP on all pilot traces.
- M7 in runner (`params.m7`), on a no-cool-down copy of each trace.
- `theory/adversarial.py`: hill-climbing search for worst ALG/P*. Reproduces the known tight bound 2 for greedy on TCP-ack (c_s = 0). With c_s = 1, deadlines, refreshes, capacity: Greedy-D and P5 reach 2.12 in a short search (not a proof; more search in Phase 4).
- `policies/mla.py`: P9 OnlTree depth 2 (maturity of quasi-root + Urgent extra leaves; deadline via OnlTreeD at the guard). Adaptations documented; paper guarantee not claimed.
- PROJECT_SPEC §14 amendments added.
- **Pilot (10 eval seeds, μ ≈ 2 per Δ, λΔ = 14; not a paper result):** P5 3.222/day, M7 1.170 | P8 oracle 3.121, 1.151 | P3 3.235 | P7 3.239 | P9 3.256 | P5-static 3.446 | tuned P1 3.559 | tuned P2 3.901 | P0 12.27. Zero violations for all guarded policies. P5 is 74% below P0 but only 9.5% below the best tuned P1/P2 (O3 target 15% not met here) and 0.4% below P3.

## 2026-12-06 — Quick pilot sweep + Phase 3 base
- P8 accepts `k_values` (geometric grid) for large λΔ. `experiments/quick_sweep.py`: 18-cell pilot (λΔ × arrivals × refresh). Results and reading: `docs/pilots/quick_sweep_2026-12-06.md`. Headline: P5 ≈ P8 oracle under Poisson; 9–16% behind P7/P9 under 20× bursts at λΔ ≥ 50 (count-threshold structure); 1-day λ̂ window narrows it.
- Dependencies (spec-mandated) added and pinned: scikit-learn 1.9.1, river 0.27.0, folktables 0.0.12 (+ pandas 3.1.2 etc.); all have Python 3.11 and 3.13 wheels.
- `data/loaders.py`: Adult (45,222 × 104), Covertype (581,012 × 54, target Cover_Type == 2), ACSIncome via folktables (by state/year); downloads cached in `data_cache/` with SHA-256 recorded.
- `models/sisa.py`: sharded ensemble, deterministic per-shard seeds, exact erasure by shard retrain, cost meter (sample-passes + CPU s). **M9 test: rebuilt shards bit-identical to fresh retrain for LR, HGB, RF.**

## 2026-12-06 — Phase 3: hybrid trigger, real-training harness
- D13 hybrid trigger for P5/P6 (count k* or exposure balance); D14 harness design; D15 λ̂ window default 1 d (pilot-chosen; re-tune in Phase 4). Sweep rerun appended to `docs/pilots/quick_sweep_2026-12-06.md`.
- `data/streams.py` (ordered timestamped streams: ACS by year, Adult age-quartile drift, Covertype file order), `stream/drift.py` (River ADWIN refreshes on the refresh-only model), `experiments/real_harness.py` (requests target in-window records; engine schedule replayed on the real SISA model; M8, M9 by route, CPU s / sample-passes, calibration by least squares).
- Real pilot (Adult, LR, 2 seeds): M9 0 failures, accuracy within 0.05 pp of P0; **measured c_a ≈ 0** (fit-only), so real compute savings are small — c_a/c_s must be a swept scenario parameter. ADWIN found 0 refreshes on ACSIncome-WY (too small) → use a larger state.

## 2026-12-06 — Phase 3: realistic c_a (b), cost-ratio sweep (a), M10/M11, D14 check
- `models/pipeline.py`: retrain = per shard (load from disk + fit) + fixed (validate on held-out records + deploy via joblib), each step timed; disk path proven bit-identical to in-memory fit. Harness uses it for erasure retrains and refreshes (`params.pipeline`).
- Calibration (first pass, unpinned threads — superseded by `docs/pilots/real_validation_2026-12-06.md`).
- `experiments/cost_ratio_sweep.py` (`docs/pilots/cost_ratio_sweep_2026-12-06.md`): savings vs P0 ≈ 0 at c_a = 0, −51…−73% at c_a/c_s = 5; vs best tuned P1/P2 ≈ 0 under Poisson for c_a ≤ 5, −9…−23% at 50 (λ̂ window pinned 7 d in this run).
- M11 (`experiments/throughput.py`): replayed-log controller loop 10k–150k events/s; decision p99 < 10 µs (P3/P7/P9), 369 µs (P5, k* cache misses).
- Real-mode M10 (`m10_out_of_sample`: calibrate on P0/P3, predict P5/P7/P9 CPU) and D14 ADWIN-consistency check added to the harness.
- Sweeps no longer pin λ̂ window (use D15 default).

## 2026-12-06 — Phase 3 validation (clean timing)
- Root cause of noisy CPU timings (R² 0.35 on ACS, HGB ratio 1.0): BLAS/OpenMP worker threads spin under contention and `process_time` counts it. Fix: harness pins threads (`params.threads`, default 1) via threadpoolctl; all real runs re-executed sequentially.
- `docs/pilots/real_validation_2026-12-06.md`: Adult (LR/HGB/RF), ACSIncome-GA 2014–18, Covertype 200k. M9 0 failures everywhere; M8 identical across policies (≤ 0.05 pp); measured c_a/c_s 3.0–5.7 (2.1 on Covertype, poorly identified); real M10 out of sample ≤ 3.2% on Adult/ACS, +12…29% on Covertype (no batch-size variation in calibration set); D14 shift ≤ 0.11 d on Adult, ~4 d on ACS. Erasure CPU vs P0: P5 −69…−96%.

## 2026-12-06 — Phase 4 (full simulation grid)
- D20: λ̂ window 0.5 d chosen on tuning seeds (mean regret 0.9%). D21: reduced design (core factorial 81 cells + sensitivity + Pareto-h + M12). D22: non-core grids at 10 seeds (runtime).
- `experiments/stats.py` (bootstrap CI, paired Wilcoxon, Holm), `experiments/grid.py` (parallel factorial/OAT runner, `--seed-set tune` for tuning-only experiments), `experiments/analyze.py` (H1–H5, O2–O7, tables, 6 figures), `viz/style.py` (fixed validated palette + markers per policy).
- Results: `docs/phase4_results.md`, `paper/tables/`, `paper/figures/`; raw per-seed rows archived in `results_archive/phase4/` (gzip + config + git meta).
- Headline: 0 violations everywhere; H1 met in 62/81 cells (all with c_a/c_s ≥ 5); vs best tuned P1/P2 median −3.7% (15% only in 12/81; −18% with two deadline tiers); beats P8 fixed-k oracle (median −2.2%); ≈ tie with P7/P9; mean M7 1.19; M12 worst 7.6%; P6 adds nothing; H5 not observable with tuned baselines.

## 2026-12-07 — Tiers + practice grids (D23), Phase 5, Phase 6 (autonomous run while Goat away)
- D23 grids: deadline tiers (18 cells × 30 seeds) and untuned practice baselines (81 cells × 30 seeds), archived. Two tiers: P5 −18.3% (median) vs best tuned; **P7 ties P5** there. H5 not supported: fixed-k violations come from sparse traffic, not bursts (highest under Poisson).
- Phase 5: hash-chained ledger (SHA-256; edit/delete/reorder/forged-hash tests), `verified` entries from real-mode M9 checks, per-run compliance reports (E1–E4; written by both runners), energy as measured CPU-s per erased request + saving vs P0 (D24), Streamlit demo (`app/streamlit_app.py`, logic in `erasure/demo.py`, headless test), demo deps pinned in `requirements-demo.txt`.
- Phase 6: paper draft `paper/main.tex` (+ `sections/`), every number generated from result files by `erasure.viz.paper_numbers` into `paper/generated/`; pipeline figure; bibliography extended with verified tool/data entries (River, ADWIN, folktables, scikit-learn, HiGHS, survey). Goat-owned sections boxed as drafts. README rewritten.

## 2026-12-07 — D25 reruns (real mode 5 seeds; secondary grids 30 seeds); deck v2
- Secondary grids at 30 seeds: sensitivity margins P5 vs best tuned −1.8…−4.4% (two tiers −18.3%); M12 worst 7.4%. Directions unchanged.
- Real mode 5 seeds: M10 out of sample ≤ 4.8% on every dataset (Covertype now +3…+5%; the −18% at 2 seeds did not hold); c_a/c_s 2.3–5.6; P5 CPU −70…−97% vs P0; M9 0 failures.
- **Changed conclusion:** the D14 refresh-only simplification is not negligible on every seed (up to 12.6 d shift; 1 of 15 detections missed for Adult-LR). Paper text and threats updated; `real_summary` now records max shift and missed detections.
- Deck v2: slide 9 flowchart redrawn for the final policy (hold removed), slide 4 novelty box updated.

## 2026-12-07 — Items 3, 4, 6 and MVP
- **CI** (`.github/workflows/tests.yml`): pytest on Python 3.11 and 3.13, green. First run caught `contourpy==1.4.0` (needs ≥ 3.12) → pinned 1.3.3.
- **Exact MDP** (`theory/mdp.py`, `experiments/mdp_study.py`, `docs/theory/mdp_study.md`): relative value iteration on (pending, distinct shards, oldest age), Richardson-extrapolated; matches the renewal formula to ≤ 0.01%. Over 36 settings the renewal threshold (P5's k*) is within median 0.10%, max 3.0% of the optimum; the static g(k) threshold is up to 115% worse. Optimal policy: monotone in age (0 violations), more distinct shards never triggers retraining (0), monotone in pending count except 29/4.9M states at the state-space cap. Structural conjecture boxed for Goat.
- **Adversarial study** (`experiments/adversarial_study.py`, `docs/theory/adversarial_study.md`): TCP case 2.00 with and without refreshes. **P5's count trigger is fooled by bursts followed by a free refresh (worst 4.15; argument suggests unbounded)**; Greedy-D/MLAP stay ≤ 2.29. Reported in paper §4; possible remedy flagged as a Goat decision.
- **MVP app**: five tabs (simulate, replay a log, experiment results, real training, how it works), report/ledger downloads, bundled sample log, `Makefile`, README quickstart, screenshots in `docs/mvp/`; 569 tests pass.

## 2026-12-07 — Windows fixes after the first user test
- All text file reads/writes now use UTF-8 explicitly (Windows defaulted to cp1252 and garbled "—"/"·" in the archived reports). Guarded by `tests/test_encoding.py` (AST-based).
- Compliance report E3 reason counts are restricted to the scoring window (retrains starting ≤ horizon), so they add up to M5. Test: `test_reason_codes_match_retrain_count`.
- The user's Windows run of `configs/example.yaml` (commit 1a1f891b) matches Linux metrics exactly.

## 2026-12-07 — IEEE journal version of the paper
- `paper/main_ieee.tex`: IEEE Computer Society journal layout (IEEEtran `journal,compsoc`, target TKDE), same section sources as `main.tex`. Authors, acknowledgments and biographies left as placeholders.
- Two builds via `make paper-ieee`: `main_ieee.pdf` (draft: Goat notes + [VERIFY] tags shown) and `main_ieee_submission.pdf` (notes/tags hidden, `refs_submission.bib` without VERIFY notes). The two unresolved content drafts (structural conjecture; D26 argument sketch) stay boxed in both.
- Shorter IEEE abstract (`sections/abstract_ieee.tex`, ~210 words, same numbers as the long abstract); Index Terms added.
- Shared sections now use layout hooks (`widetable`, `widefigure`, `\singlefigwidth`, `\introheading`, `\dropcap`, `\goatnote`); wide tables/figures span both columns; the renewal proposition is split over four lines; build is free of overfull boxes and undefined references; all fonts embedded, no Type 3.
- Needs the TeX package `texlive-publishers` (IEEEtran).

## 2026-12-08 — Dashboard redesign
- New six-tab dashboard (`app/streamlit_app.py`): Overview · Live demo · Stream Processing · Operations Research · Ethical AI · Novelty & evidence. Logic in `src/erasure/dashboard.py`, tested in `tests/test_dashboard.py` (presets, timelines, counters, explanations, cost curve vs worked example, ledger tamper states, archive views, novelty matrix, headless run of every tab).
- Live demo: four one-click scenarios, side-by-side animated timelines (retrain-on-request vs P5), running counters, plain-English reason for each retrain.
- Novelty & evidence: related-work feature matrix transcribed from `docs/related_work_matrix.md` with evidence level; claims mapped to measured evidence, including unsupported claims.
- Charts use Altair (already a Streamlit dependency); no new dependency. Old five-tab app and its screenshots replaced; `docs/DEMO_GUIDE.md` rewritten.
