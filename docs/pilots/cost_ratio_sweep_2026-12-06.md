# c_a/c_s ratio sweep (decision (a), 2026-12-06) — pilot, NOT a paper result

`python -m erasure.experiments.cost_ratio_sweep` · c_s = 1, h = 0.5, Δ = 7 d, S = 20, rare refreshes (0.1/d), 5 eval + 3 tuning seeds. **λ̂ window was pinned to 7 d in this run** (pre-D15), which handicaps P5 under bursts (see quick-sweep diagnostic).

Cost per day; last three columns: hybrid P5 vs P0, vs best tuned P1/P2, vs best of {P1t, P2t, P3, P7, P9}.

| λΔ | arrivals | c_a | P0 | P1 tuned | P2 tuned | P3 | P5 count | P5 hybrid | P7 | P9 | P8 oracle | P5 vs P0 | vs best tuned P1/P2 | vs best simple |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 | mmpp20 | 0 | 6.46 | 5.98 | 6.50 | 12.15 | 6.65 | 6.53 | 6.82 | 6.56 | 6.50 | +1% | +9.2% | +9.2% |
| 50 | mmpp20 | 0.5 | 8.30 | 6.59 | 7.41 | 12.20 | 7.45 | 7.27 | 7.01 | 7.15 | 7.41 | -12% | +10.4% | +10.4% |
| 50 | mmpp20 | 5 | 24.91 | 9.35 | 11.22 | 12.62 | 9.38 | 9.18 | 8.42 | 8.49 | 9.53 | -63% | -1.8% | +9.0% |
| 50 | mmpp20 | 50 | 190.95 | 18.97 | 47.46 | 16.87 | 16.11 | 15.75 | 15.01 | 15.00 | 15.87 | -92% | -17.0% | +5.0% |
| 50 | poisson | 0 | 7.65 | 7.70 | 7.50 | 13.15 | 7.53 | 7.53 | 8.84 | 8.43 | 7.50 | -2% | +0.4% | +0.4% |
| 50 | poisson | 0.5 | 10.75 | 8.40 | 8.26 | 13.20 | 8.28 | 8.28 | 9.04 | 9.16 | 8.25 | -23% | +0.3% | +0.3% |
| 50 | poisson | 5 | 38.61 | 11.05 | 10.44 | 13.65 | 10.46 | 10.46 | 10.67 | 10.71 | 10.44 | -73% | +0.2% | +0.2% |
| 50 | poisson | 50 | 317.27 | 19.60 | 19.61 | 18.16 | 17.97 | 17.75 | 17.77 | 17.80 | 17.92 | -94% | -9.4% | -0.1% |
| 500 | mmpp20 | 0 | 62.30 | 37.50 | 40.68 | 125.76 | 40.62 | 38.12 | 34.57 | 33.17 | 40.79 | -39% | +1.6% | +14.9% |
| 500 | mmpp20 | 0.5 | 65.86 | 38.21 | 41.34 | 125.80 | 41.06 | 38.58 | 35.05 | 34.83 | 41.49 | -41% | +1.0% | +10.8% |
| 500 | mmpp20 | 5 | 97.97 | 44.59 | 47.28 | 126.20 | 45.13 | 42.49 | 38.41 | 39.15 | 46.58 | -57% | -4.7% | +10.6% |
| 500 | mmpp20 | 50 | 419.07 | 85.81 | 87.25 | 130.20 | 68.81 | 66.32 | 60.56 | 60.49 | 70.86 | -84% | -22.7% | +9.7% |
| 500 | poisson | 0 | 56.96 | 42.73 | 41.29 | 113.62 | 40.96 | 40.97 | 41.08 | 38.57 | 41.29 | -28% | -0.8% | +6.2% |
| 500 | poisson | 0.5 | 60.53 | 43.44 | 41.68 | 113.66 | 41.44 | 41.36 | 41.48 | 40.54 | 41.68 | -32% | -0.8% | +2.0% |
| 500 | poisson | 5 | 92.68 | 48.76 | 45.19 | 114.06 | 45.19 | 45.30 | 45.06 | 45.63 | 45.19 | -51% | +0.3% | +0.5% |
| 500 | poisson | 50 | 414.18 | 74.16 | 71.25 | 118.06 | 70.38 | 69.92 | 70.06 | 70.04 | 70.74 | -83% | -1.9% | -0.2% |

## Reading
- Savings vs P0 scale with c_a/c_s: ≈ 0 at c_a = 0 (batching cannot pay when retraining has no setup cost), −12…−41% at 0.5, −51…−73% at 5, −83…−94% at 50.
- vs best *tuned* P1/P2: ≈ 0 under Poisson for c_a ≤ 5 (tuned size threshold is already near-optimal there), and −9…−23% at c_a = 50. **O3's 15% target is met only at high c_a/c_s.**
- Under bursts, P7/P9 remain best (with the 7-day λ̂ window); P9 is strongest at λΔ = 500.
- Measured c_a/c_s with a realistic pipeline is 1–6 (calibration doc) — the regime where P5 ≈ best tuned baseline. The paper's advantage must therefore rest on: no tuning needed (P5 matches tuned/oracle k from theory), deadline guarantee, refresh awareness, and high-setup-cost regimes — not on large compute savings over a well-tuned threshold.
