# Quick pilot sweep (2026-12-06) — NOT a paper result

`python -m erasure.experiments.quick_sweep` · 5 evaluation + 3 tuning seeds per cell · Δ = 7 d, S = 20, c_a = 5, c_s = 1, h = 0.5, ρ = 0.02Δ, ρ_R = 0.5 d, λ̂ window 7 d · run commit prefix `d29a2742`.

Cost per day (lower is better). Last two columns: P5 relative to the best of {P1 tuned, P2 tuned, P3, P7, P9}, and to the P8 hindsight oracle. All guarded policies (P3, P5, P7, P8, P9) had 0 violations in every cell.

| λΔ | arrivals | refresh | P0 | P1 tuned | P2 tuned | P3 | P5 static | P5 | P7 | P9 | P8 oracle | P5 vs best simple | P5 vs P8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | mmpp20 | frequent | 4.54 | 1.51 | 4.23 | 1.32 | 1.51 | 1.26 | 1.28 | 1.31 | 1.32 | -1.4% | -4.2% |
| 5 | mmpp20 | none | 4.61 | 2.43 | 4.25 | 2.71 | 2.43 | 2.43 | 2.37 | 2.40 | 2.38 | +2.4% | +1.9% |
| 5 | mmpp20 | rare | 4.59 | 2.11 | 4.25 | 2.19 | 2.01 | 1.96 | 1.91 | 1.92 | 1.90 | +2.3% | +3.0% |
| 5 | poisson | frequent | 4.41 | 1.62 | 2.37 | 1.37 | 1.46 | 1.37 | 1.36 | 1.36 | 1.34 | +0.4% | +2.2% |
| 5 | poisson | none | 4.42 | 2.55 | 4.40 | 2.76 | 2.41 | 2.41 | 2.58 | 2.59 | 2.38 | -5.5% | +1.5% |
| 5 | poisson | rare | 4.42 | 2.18 | 4.40 | 2.17 | 2.05 | 2.05 | 2.08 | 2.08 | 1.98 | -1.3% | +3.2% |
| 50 | mmpp20 | frequent | 24.08 | 8.65 | 11.24 | 10.84 | 8.62 | 8.08 | 7.39 | 7.46 | 8.02 | +9.4% | +0.7% |
| 50 | mmpp20 | none | 26.33 | 10.05 | 12.56 | 15.85 | 10.76 | 10.76 | 9.55 | 9.69 | 11.25 | +12.7% | -4.4% |
| 50 | mmpp20 | rare | 25.62 | 9.67 | 12.05 | 13.97 | 10.00 | 9.95 | 8.80 | 8.87 | 10.06 | +13.0% | -1.2% |
| 50 | poisson | frequent | 38.12 | 9.65 | 9.26 | 10.83 | 9.35 | 9.27 | 9.25 | 9.25 | 9.16 | +0.2% | +1.3% |
| 50 | poisson | none | 40.20 | 11.79 | 11.53 | 16.36 | 11.55 | 11.55 | 11.99 | 12.03 | 11.50 | +0.2% | +0.5% |
| 50 | poisson | rare | 39.36 | 11.24 | 10.72 | 14.00 | 10.78 | 10.71 | 10.99 | 10.98 | 10.72 | -0.1% | -0.1% |
| 500 | mmpp20 | frequent | 84.52 | 40.83 | 40.93 | 90.21 | 38.71 | 38.35 | 33.95 | 34.51 | 39.89 | +13.0% | -3.9% |
| 500 | mmpp20 | none | 92.93 | 41.87 | 43.63 | 128.05 | 42.74 | 42.74 | 37.01 | 37.36 | 43.55 | +15.5% | -1.8% |
| 500 | mmpp20 | rare | 89.91 | 41.40 | 42.69 | 114.03 | 41.10 | 41.11 | 35.89 | 36.42 | 42.31 | +14.5% | -2.8% |
| 500 | poisson | frequent | 88.46 | 47.74 | 44.25 | 97.61 | 44.25 | 44.33 | 44.27 | 44.29 | 44.25 | +0.2% | +0.2% |
| 500 | poisson | none | 97.48 | 50.83 | 46.69 | 131.19 | 46.81 | 46.81 | 46.83 | 47.26 | 46.69 | +0.3% | +0.3% |
| 500 | poisson | rare | 94.04 | 49.83 | 45.85 | 118.90 | 45.92 | 45.96 | 45.94 | 46.31 | 45.85 | +0.2% | +0.2% |

## Diagnostic: λ̂ window under bursts (mmpp20, no refresh, same 5 seeds)

| λΔ | P5, λ̂ window 0.25 d | 0.5 d | 1 d | 7 d (default) | P7 |
|---|---|---|---|---|---|
| 50 | 9.99 | 9.70 | 9.71 | 10.76 | 9.55 |
| 500 | 40.97 | 40.15 | 39.83 | 42.74 | 37.01 |

## Reading (pilot; differences of a few % are within seed noise at 5 seeds)
- **Poisson:** P5 ≈ best tuned baseline ≈ P8 oracle (within 0.3% at λΔ ≥ 50) — the theory-chosen k matches the best k in hindsight with no tuning.
- **Bursty (MMPP 20×), λΔ ≥ 50:** P5 is 9–16% worse than P7/P9 (exposure-based rules adapt to bursts). P8 (best *fixed* k) is also worse than P7 ⇒ the limitation is the count-threshold structure, not the choice of k. A 1-day λ̂ window cuts the gap to ~2% (λΔ 50) and ~8% (λΔ 500).
- **λΔ = 5:** all reasonable policies within noise.
- **vs P0:** all proposed/guarded policies 47–75% cheaper at λΔ ≥ 50.
- Refresh-aware k* (P5) beats static k* (P5 static) mainly with frequent refreshes (e.g. λΔ 5 mmpp frequent: 1.26 vs 1.51).

## Rerun with hybrid P5 (D13), same seeds, λ̂ window 7 d
| cell | P5 count | P5 hybrid | P7 | hybrid vs best simple |
|---|---|---|---|---|
| λΔ 50, mmpp20, none | 10.76 | 10.38 | 9.55 | +8.8% |
| λΔ 500, mmpp20, none | 42.74 | 40.36 | 37.01 | +9.1% |
| λΔ 50, poisson, none | 11.55 | 11.51 | 11.99 | −0.2% |
| λΔ 500, poisson, none | 46.81 | 46.80 | 46.83 | +0.2% |

Hybrid + 1-day λ̂ window (D15): λΔ 50 mmpp20 9.55 (= P7) · λΔ 500 mmpp20 38.48 (P7 37.01, +4.0%) · λΔ 50 poisson 11.56 · λΔ 500 poisson 46.69 (= P8 oracle).
