# Real-training validation (clean timing, 1 BLAS/OpenMP thread, runs executed sequentially) — 2026-12-06, pilot seeds

Pipeline per erasure retrain: per shard (load from disk + fit) + fixed (validate on 2,000 held-out records + deploy). S = 20, 2 requests/day, Δ = 7 d. Calibration = least squares of CPU s per retrain on #shards (all policies pooled). M10 (real) = calibrate on P0 + P3 retrains only, predict P5/P7/P9 total erasure CPU (out of sample).

| data | learner | seeds | refreshes/seed | c_a (CPU s) | c_s (CPU s) | **c_a/c_s** | R² | M10 out-of-sample error | M9 failures | max violations (guarded) | D14 mean shift (d) / missed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Adult | LR | 1 | 3.0 | 0.0232 | 0.0057 | **4.1** | 0.897 | P5 -2.4%, P7 -1.2% | 0 | 0.000 | 0.11 / 0 of 12 |
| Adult | HGB | 1 | 2.0 | 0.4479 | 0.1491 | **3.0** | 0.968 | P5 +3.2%, P7 +2.7% | 0 | 0.000 | 0.00 / 0 of 8 |
| Adult | RF | 1 | 2.0 | 0.2875 | 0.0509 | **5.7** | 0.914 | P5 +1.4%, P7 +3.0% | 0 | 0.000 | 0.00 / 0 of 8 |
| ACSIncome GA 2014–18 | LR | 2 | 1.0 | 0.0120 | 0.0036 | **3.3** | 0.904 | P5 +2.5%, P7 +0.4%, P9 +2.1% | 0 | 0.000 | 4.29 / 0 of 10 |
| Covertype (200k rows) | LR | 2 | 113.5 | 0.0145 | 0.0071 | **2.1** | 0.799 | P5 +14.0%, P7 +12.2%, P9 +28.9% | 0 | 0.000 | 0.00 / 0 of 1135 |

Measured erasure CPU seconds (mean over seeds) and prequential accuracy:

| data | learner | P0 | P3 | P5 | P7 | P9 | P5 vs P0 | accuracy range across policies |
|---|---|---|---|---|---|---|---|---|
| Adult | LR | 11.6 | 2.1 | 3.1 | 2.5 | – | -73% | 0.8154–0.8159 |
| Adult | HGB | 241.2 | 52.2 | 75.2 | 62.8 | – | -69% | 0.7947–0.7949 |
| Adult | RF | 136.4 | 21.5 | 32.9 | 26.0 | – | -76% | 0.7730–0.7735 |
| ACSIncome GA 2014–18 | LR | 17.6 | 3.8 | 5.1 | 4.6 | 4.6 | -71% | 0.7924–0.7924 |
| Covertype (200k rows) | LR | 7.8 | 0.0 | 0.3 | 0.3 | 0.4 | -96% | 0.7839–0.7839 |

## Reading
- **M9:** zero failures on every dataset and learner, across shard-retrain and both refresh routes.
- **M10 (real, out of sample):** |error| ≤ 3.2% on Adult (3 learners) and ACSIncome (O1 target ≤ 5%) — the linear cost model c_a + c_s·#shards, calibrated on P0/P3, predicts P5/P7/P9. **Exception: Covertype +12…+29%** — with ~114 refreshes per stream almost every request piggybacks, P3 runs no erasure retrains and P0's retrains are all single-shard, so the calibration set has no variation in #shards (R² 0.80) and c_a, c_s are poorly identified. Calibration must use a policy mix with varied batch sizes.
- **c_a/c_s measured 2.1–5.7** with a realistic pipeline (3.0–5.7 where well identified) (fit-only timing gave ≈ 0; unpinned threads inflated per-shard cost for HGB, giving 1.0 earlier — superseded).
- **M8:** prequential accuracy identical across policies to ≤ 0.05 pp (O6 met).
- **D14:** on Adult, ADWIN on the replayed model (erasure retrains included) fires within ≤ 0.11 d of the refresh-only detections with no misses ⇒ the simplification is negligible there; on ACSIncome-GA the single detection shifts by ~4 d (long, weak-drift segment).
- ACSIncome-GA has ~1 refresh per 600-day stream at ADWIN δ = 0.002 (weak year-to-year drift): it is a *rare-refresh* dataset; Adult (injected drift) gives 2–3; Covertype (spatial order) ~114 per 200-day stream — a *frequent-refresh* dataset where nearly all erasures piggyback (P5 −96% CPU vs P0).
