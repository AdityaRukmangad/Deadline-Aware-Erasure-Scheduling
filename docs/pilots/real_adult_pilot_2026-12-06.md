# Real-training pilot: Adult, LR, S = 20 (2026-12-06) — NOT a paper result

`python -m erasure.experiments.real_harness --config configs/real_adult_pilot.yaml` · 2 seeds · run `20261206T190315570558Z-b377dad7`.

| policy | sim total cost | violations | erasure retrains | real erasure CPU s | prequential acc | AUC | M9 failures |
|---|---|---|---|---|---|---|---|
| P0-immediate | 2300.3 | 0.000 | 378 | 8.22 | 0.8145 | 0.8770 | 0 |
| P3-lazy-deadline | 1097.9 | 0.000 | 24 | 5.64 | 0.8141 | 0.8770 | 0 |
| P5-proposed-A | 907.8 | 0.000 | 48 | 7.02 | 0.8144 | 0.8770 | 0 |
| P7-greedy-D | 952.0 | 0.000 | 34 | 6.41 | 0.8142 | 0.8770 | 0 |

Calibration over 975 measured erasure retrains (cost = c_a + c_s·#shards):
- CPU seconds: c_a = -0.0003, c_s = 0.0223, R² = 0.944
- sample-passes: c_a = 149, c_s = 9366, R² = 0.989

## Reading
- M9: zero failures over all checks, all three routes (shard retrain, refresh window, refresh exclusion).
- M8: prequential accuracy within 0.05 pp of P0 for every policy (O6 target 0.5 pp).
- **Measured fit cost has c_a ≈ 0** (in-process fit only): c_a/c_s ≈ 0 in CPU s and ≈ 0.016 in sample-passes, vs the assumed 5. Real CPU savings vs P0 are therefore small (P5 −14%, P3 −30% here). In production, c_a is dominated by fixed overheads this harness does not measure (data loading, validation, deployment). The c_a/c_s ratio must be treated as a scenario parameter and swept; savings claims must be stated per ratio.
- Measured retrain time per shard is tens of milliseconds, far below the simulated ρ = 0.02Δ (D14).
