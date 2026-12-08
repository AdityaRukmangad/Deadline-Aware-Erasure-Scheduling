# Handoff — autonomous run, 2026-12-07 (read this first)

All phases (0–6) are built, run and committed on `claude/dazzling-ptolemy-ntexp3`. 561 tests pass. The paper draft compiles: `paper/main.pdf` (15 pages).

## What was done while you were away
1. **Your two Phase-4 items (D23):** deadline tiers as a grid factor (18 cells × 30 seeds) and untuned practice baselines (81 cells × 30 seeds).
2. **Phase 5:** hash-chained ledger + tamper tests, `verified` entries from real-mode erasure checks, per-run compliance reports (E1–E4), energy as measured CPU-seconds (D24), Streamlit demo (`streamlit run app/streamlit_app.py`).
3. **Phase 6:** paper draft (`paper/main.tex`, `paper/sections/`), every number generated from result files (`paper/generated/`), pipeline figure, README, bibliography extended (only retrieved records).
4. Final real-mode runs (Adult × LR/HGB/RF, ACSIncome-GA, Covertype) with clean timing, archived in `results_archive/real/`.

## Results you should know before reading the paper
- **0 deadline violations** for every guarded policy in every grid.
- P5 vs retrain-on-request: ≥ 30% less compute in all cells with c_a/c_s ≥ 5 (measured c_a/c_s 2.3–5.6).
- P5 vs best tuned periodic/threshold: median −3.7% (≥ 15% in only 12/81 cells). vs P8 hindsight-best fixed k: median −2.2% (better in 49/81). vs Greedy-D / MLAP: ≈ tie.
- **Two deadline tiers: −18% vs best tuned — but Greedy-D ties P5 there.** The gain is adaptivity, not the renewal threshold specifically.
- **H2 (hold rule) and H5 (bursts cause violations) are not supported.** The paper says so.
- Real-mode cost model (5 seeds): out-of-sample error ≤ 4.8% on every dataset. **The refresh-only drift-detection simplification is not negligible on every seed** (up to 12.6 d shift; 1 of 15 detections missed for Adult-LR) — stated in the paper.

## New since the handoff (items 3, 4, 6, MVP)
- **MVP app ready:** `make setup-demo && make demo` (six-tab dashboard: overview, live demo, SPA, OR, Ethical AI, novelty & evidence; screenshots in `docs/mvp/`). CI green on Python 3.11 and 3.13.
- **Exact MDP:** P5's renewal threshold is within median 0.10% (max 3.0%) of the true optimum over 36 settings; the optimal policy looks like a pending-count threshold that falls with age → structural theorem candidate (boxed in §4).
- **Adversarial:** P5's count trigger can be fooled by a burst followed by a free refresh (worst 4.15; argument suggests unbounded). **Decision D26 is yours** (keep and state it, or gate the trigger; gating needs a grid re-run).

## Decisions I made without you (all in `docs/decisions.md`, marked CC)
| ID | Decision | Revisit if… |
|---|---|---|
| D20 | λ̂ window 0.5 d (chosen on tuning seeds) | you want a different selection rule |
| D21 | reduced grid design (core factorial + one-at-a-time) | a reviewer asks for the full factorial |
| D22 | (superseded by D25: everything now at 30 seeds; real mode at 5) | — |
| D23 | tiers grid + practice baselines (P1 T = Δ/2, P2 k = 10) | you prefer other practice settings |
| D24 | energy = CPU-seconds; no kWh/CO₂e unless you supply sourced factors | you want CO₂e in the paper |

## Your to-do list (only you can do these)
1. **Read the boxed DRAFT sections** in `paper/main.pdf`: Introduction, Related work, Analysis (verify Proposition 1 proof and Proposition 2 derivation), Responsible-AI, Conclusion.
2. **Resolve every red [VERIFY]** in the PDF: GDPR Art. 12(3)/17 wording, DPDP Act section number, author/affiliation, repository URL, and the bibliography entries flagged "VERIFY" (River year, scikit-learn volume/pages, JRP-D/HiGHS/can-order online-first years, SISA pages, MLAP author list, IoV paper abstract).
3. **Read in full** (paywalled; abstract-level only so far): Wu et al. TNSE 2026, MADLM (Comput. J. 2025), FELEMN (TKDE 2025). Adjust the novelty sentence if they overlap more than their abstracts suggest.
4. **Framing call:** the honest headline is "deadline-safe, tuning-free, near-optimal, auditable" rather than "large savings". Decide venue accordingly (EJOR/C&OR need the theory section firmed up; TKDE would weigh the system + real-training evidence more).
5. Optional: the worst-case question (does a free refresh change the competitive ratio?) is the open theory item if you want a stronger OR contribution.

## How to regenerate everything
See `README.md` → *Reproduce*. Raw per-seed results for every reported grid are in `results_archive/` (with configs and git commit hashes).
