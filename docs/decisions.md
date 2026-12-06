# Decision log

| ID | Date | Decision | Decided by | Rationale |
|---|---|---|---|---|
| D1 | 2026-12-06 | **Single retrain executor (capacity 1); deadline guard fires at Δ − 2ρ.** Applies to all policies, P0 included (P0 queues). | Goat (accepted CC recommendation) | Guard at Δ − ρ is unsafe if a retrain is already running; capacity 1 is realistic and keeps the hard guarantee provable. |
| D2 | 2026-12-06 | **A drift refresh clears requests pending at its *start* (data snapshot); those count as erased at refresh *end*, and only if end ≤ arrival + Δ.** Refresh duration ρ_R is a parameter. | Goat (accepted) | A refresh cannot exclude records requested after its snapshot. |
| D3 | 2026-12-06 | **Deadlines run from event time.** Requests seen after their slack is already ≤ 0 are logged as a separate violation category ("late-arrival"), not counted against the policy. | Goat (accepted) | Legal clock starts at the request; policy cannot act on unseen events. |
| D4 | 2026-12-06 | Deck slide 9 must present the closed-form k* as an approximation; method uses exact minimisation of g(k). | Goat (accepted) | Spec §4: closed form up to ~100% error when k* is not ≪ S. |
| D5 | 2026-12-06 | `requires-python >= 3.11`; dev container runs 3.13. | Goat (accepted) | CLAUDE.md asks 3.11; no 3.11-only features needed. |
| D6 | 2026-12-06 | Kafka/PyFlink demo cut by default; replay-from-log harness is the streaming bar. Revisit after Phase 4. | Goat (accepted) | Time budget; replay meets §6 minimum. |
