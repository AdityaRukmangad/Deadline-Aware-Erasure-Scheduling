# Calibration with the full retrain pipeline (decision (b), 2026-12-06) — pilot, 1 seed per learner

Adult stream, S = 20, W = 8000, 2 requests/day, Δ = 7 d. Each erasure retrain = per shard (load rows from disk + fit) + fixed (validate on 2,000 held-out records + deploy: joblib dump of all shard models). Least squares of cost per retrain on #shards rebuilt, pooled over P0/P3/P5/P7 schedules. Runs: `configs/real_adult_calib_{lr,hgb,rf}.yaml`.

| learner | n retrains | c_a (CPU s) | c_s (CPU s) | **c_a/c_s** | R² | c_a/c_s (wall) | mean validate s | mean deploy s |
|---|---|---|---|---|---|---|---|---|
| lr | 514 | 0.0753 | 0.0229 | **3.3** | 0.935 | 3.3 | 0.0137 | 0.0055 |
| hgb | 517 | 0.5882 | 0.5632 | **1.0** | 0.996 | 1.9 | 0.0857 | 0.2242 |
| rf | 517 | 0.2675 | 0.0461 | **5.8** | 0.942 | 5.8 | 0.1016 | 0.1660 |

Measured erasure CPU seconds per schedule (same trace):

| learner | P0 | P3 | P5 | P7 | P5 vs P0 | P7 vs P0 | M9 failures |
|---|---|---|---|---|---|---|---|
| lr | 39.1 | 8.3 | 12.0 | 9.1 | -69% | -77% | 0 |
| hgb | 462.3 | 164.1 | 230.6 | 201.9 | -50% | -56% | 0 |
| rf | 126.3 | 19.3 | 30.5 | 24.1 | -76% | -81% | 0 |

## Reading
- With the fixed pipeline steps included, measured c_a/c_s ≈ 1 (HGB), 3.3 (LR), 5.8 (RF): the assumed ratio 5 is inside the measured range. Fit-only timing (earlier pilot) gave c_a ≈ 0 because it omitted validation and deployment.
- Real compute savings vs P0 are large again (P5 −50% to −76%). P3 and P7 use less compute than P5 here because the simulated objective trades compute against exposure (h = 0.5 in cost units); comparing on compute alone favours the laziest guarded policy. This is why results must be reported as compute-vs-exposure Pareto curves over h (spec §8), with c_a/c_s ∈ {0, 0.5, 5, 50} as scenarios (decision (a)).
- Deploy cost dominates the fixed part for HGB (0.22 s for 20 models); it is a real but environment-specific overhead (local disk, joblib).
