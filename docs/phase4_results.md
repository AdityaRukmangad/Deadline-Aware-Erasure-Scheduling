# Phase 4 results (simulation grid) — 2026-12-06

Sources: `results_archive/phase4/*` (raw per-seed rows, gzip, with config + git meta). Core grid: 81 cells × **30** eval seeds (5 tuning seeds, disjoint). Sensitivity / Pareto-h / robustness: **30** eval seeds (D25; earlier 10-seed runs superseded). All guarded policies (P3, P5, P7, P8, P9) had **0 deadline violations in every cell of every grid** (O2). Tables: `paper/tables/`; figures: `paper/figures/`.

## Hypotheses and objectives

| item | target | result | verdict |
|---|---|---|---|
| H1 / O3a: P5 M1 ≥ 30% below P0, 0 violations (Holm) | all cells | 62/81 cells (by c_a/c_s: 0.5 → 8/27, 5 → 27/27, 50 → 27/27) | met for c_a/c_s ≥ 5 (measured 3–6); not at 0.5 |
| O3b: total cost ≥ 15% below best tuned P1/P2 | – | 12/81 cells; median -3.7%; significantly cheaper in 62, dearer in 11 | **not met** (consistent with D16 framing) |
| P5 vs P8 (best fixed k in hindsight) | – | median -2.2%; better in 49, worse in 13 of 81 | P5 (no tuning) beats the fixed-k oracle in most cells |
| P5 vs P7 Greedy-D | – | median -0.2%; better in 28, worse in 15 | roughly tied; P7 better under heavy bursts at λΔ 500 |
| P5 vs P9 MLAP | – | median -0.4%; better in 33, worse in 15 | roughly tied |
| H4 / O5: mean M7 ≤ 1.2 | ≤ 1.2 | mean 1.192 over 54 cells (λΔ ≤ 50); worst cell mean 1.361 | met on average (bound vs LP/MILP lower bound ⇒ conservative) |
| H3: analytic k* within 15% of hindsight-optimal k (Poisson) | – | 20/27 cells | mostly met; misses partly P8's k-grid resolution/cap (k ≤ 1.5λΔ) |
| H2 / O4: P6 fewer erasure-only retrains than P5 (refresh ≥ 1/Δ) | ≥ 15% fewer | P6 vs P5: +0.1% | **not supported** — hold rule redundant (D17) |
| O4 (reframed): refresh-aware k* vs static k* | ≥ 20% piggyback, ≥ 15% fewer erasure retrains | piggyback 36% vs 30%; erasure retrains -12.9% (median) | piggyback met; retrain reduction just under 15% |
| H5: bursts raise violations for P1/P2, not P5 | – | with untuned practice baselines (D23, 81 cells × 30 seeds): fixed k = 10 violates 7.8–9.9% of requests on average (max 43% per cell), **highest under Poisson**; fixed T = Δ/2 0; P5 0. P5 is a median 31% cheaper than fixed k and 22% cheaper than fixed T | **not supported** — sparse traffic, not bursts, defeats a fixed threshold |
| O7 / M12: ≤ 10% degradation under ±50% λ̂ error | ≤ 10% | worst 7.4% (underestimate 0.5×, bursty; 30 seeds) | met |
| O2: 0 violations, max latency ≤ Δ | 0 | 0 in all grids (guarded policies) | met |

## Deadline tiers as a factor (D23; 18 cells × 30 seeds; `paper/tables/tiers.md`)
- Two tiers (30% of requests with Δ/7): P5 vs best tuned P1/P2 median −18.3% (range −2.7…−32%, all significant); single deadline median −4.3%.
- **Greedy-D (P7) ties P5 with two tiers (median +0.1%)**: the gain is from per-request adaptivity, not specifically from the renewal threshold.

## Sensitivity (30 seeds; `paper/tables/sensitivity.md`)
- P5 is 1.8–4.4% below the best tuned P1/P2 for S ∈ {5,…,50}, Δ ∈ {1, 7, 30}, Zipf targets, ρ ∈ {0.005, 0.05}Δ; **−18.3% with two deadline tiers** (a single tuned k or T cannot serve both tiers).
- M7 of P5 1.11–1.16 across all sensitivity cells.

## Honest summary
- Strong: zero violations everywhere; ≥ 30% compute savings vs immediate at realistic c_a/c_s; no tuning needed yet beats the hindsight-best fixed k and the tuned baselines by a few percent; robust to ±50% rate error; clear win with heterogeneous deadlines.
- Weak: margins over strong online baselines (Greedy-D, MLAP, tuned threshold) are small (median 0–4%); the 15% target over tuned baselines is met only at high setup cost or with deadline tiers; the hold rule (P6) adds nothing; H5 is untestable with tuned baselines.

## Real-training validation, 5 seeds per run (D25; `results_archive/real/summary.json`)
- M9: 0 failures; every ledger chain verified; 100% of scored requests have a `verified` entry.
- Measured c_a/c_s 2.3 (Covertype), 3.1–5.6 (Adult LR/HGB/RF, ACSIncome LR).
- Cost model out of sample (calibrated on P0+P3, predicting P5/P7/P9): |error| ≤ 4.8% on every dataset and learner (the earlier 1–2-seed Covertype miss of −18% did not hold up).
- P5 erasure CPU vs P0: −70 … −97%; accuracy spread across policies ≤ 0.03 pp.
- **D14 simplification not negligible on every seed:** ADWIN on the model with erasure retrains moved refresh times by up to 12.6 days on single seeds (worst run mean 2.1 d) and missed 1 of 15 detections for Adult-LR. Reported in the paper (results + threats).
