# Adversarial search: do free refreshes change the worst-case ratio? (item 4) — search evidence, not a proof

`python -m erasure.experiments.adversarial_study --restarts 12 --steps 250 --seeds 4` · h = 0.5, c_a = 5, ρ → 0, ≤ 10 requests per trace; ratio = online cost / exact offline optimum without capacity (so an upper bound on the true ratio for that trace). Same search budget with and without refreshes.

| policy | setting | worst ratio, no refreshes | worst ratio, ≤ 3 free refreshes |
|---|---|---|---|
| P7 | tcp(c_s=0,no deadline) | 2.000 | 2.000 |
| P7 | jrp(S=4,Δ=3) | 2.021 | 2.117 |
| P7 | jrp(S=4,Δ=20) | 2.091 | 2.149 |
| P5 | tcp(c_s=0,no deadline) | 2.000 | 2.000 |
| P5 | jrp(S=4,Δ=3) | 2.021 | 2.117 |
| P5 | jrp(S=4,Δ=20) | 2.099 | 4.146 |
| P9 | tcp(c_s=0,no deadline) | 2.000 | 2.000 |
| P9 | jrp(S=4,Δ=3) | 2.000 | 2.117 |
| P9 | jrp(S=4,Δ=20) | 2.026 | 2.286 |
