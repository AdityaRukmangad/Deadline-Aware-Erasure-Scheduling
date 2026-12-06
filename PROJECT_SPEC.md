# PROJECT_SPEC — Deadline-Aware Co-Scheduling of Erasure Requests and Drift-Triggered Retraining in Streaming ML

Source of truth for the project. Derived from the final RVCE deck and the 17-section proposal; strengthened after a coverage audit (Dec 2026).

**Tags:** `[CC]` Claude Code does it (mechanical) · `[GOAT]` needs Goat's brainstorming/decision · `[VERIFY]` unconfirmed fact — check the source before it goes in the paper.

---

## 0. Start here (Claude Code)
1. Read this file. Do **not** code yet.
2. Propose the plan for the current phase (§11) in ≤10 bullets; wait for approval.
3. Build only `[CC]` items; for each `[GOAT]` item, prepare options + trade-offs and stop.
4. Anything touching a paper claim gets a test and a saved config.

## 1. Project in one paragraph
A sharded (SISA-style) model serves a data stream. Users file erasure requests at random times; each must be honoured within a hard deadline Δ. Retraining an affected shard is the only *exact* way to erase. Retraining per request wastes compute; waiting too long raises exposure and risks the deadline. Separately, concept-drift detectors (ADWIN) trigger full-model refreshes that rebuild every shard on recent data excluding pending deletions — which erases all pending requests at no extra cost. **We build an online controller that decides when to run an erasure retrain, batching requests (threshold k*), guarding the deadline, and holding requests when a drift refresh is likely to arrive first.** We prove/measure it against baselines and an offline optimum.

**Scope guard.** Scheduling layer only. No new unlearning algorithm, no new drift detector, no approximate unlearning, no deep nets/LLMs, no fairness framing.

## 2. Contributions (what the paper claims — all provisional until the Phase-0 novelty audit)
- **C1 Model:** a cost model for batching erasure requests under a hard legal deadline with shard-coverage (concave) batch cost.
- **C2 Analysis:** exact cost rate g(k), proven convexity ⇒ unique optimal threshold; renewal-reward cost of the (k, deadline-guard) policy; offline-optimal DP benchmark; competitive-ratio result or empirically bounded ratio.
- **C3 Co-scheduling:** treating drift-triggered refreshes as *free service events* that clear pending erasures; a hold rule P6 based on the estimated refresh hazard.
- **C4 Evidence + governance layer:** large simulation grid calibrated on real training runs, a replayable streaming harness, and an accountable erasure pipeline (tamper-evident ledger, reason-coded decisions, energy cost).

Novelty is **not** "batching deletions" — SISA already analyses batch vs sequential (see §10). The claim must be the *combination*: hard deadline + exposure + shard-coverage cost + free refresh events + provable/near-optimal online rule.

## 3. Three-subject coverage (audit result)

| Subject | Core, measurable contribution | Added in this audit (was weak) | Residual risk |
|---|---|---|---|
| **Operations Research** | Cost model (setup c_a, per-shard c_s, exposure h, deadline Δ, retrain time ρ); EOQ-style batching; threshold k*; offline DP optimum; sensitivity/Pareto analysis | Convexity proposition (§4, P1); renewal-reward cost with deadline guard (P2); greedy "delay = cost" baseline from online-algorithms literature (P7); competitive-ratio target (C-1) | Strong modelling, **no theorem yet** — Goat must own P2 and C-1 |
| **Stream Processing & Analytics** | Event-time stream of requests and data; sliding-window/EWMA rate estimator λ̂; burst handling (MMPP); ADWIN drift detection; prequential evaluation; controller as a stateful streaming operator | Event-time vs arrival-time separation, watermark/late-request handling, replayable log source, controller throughput/latency (M11), optional Kafka/PyFlink replay | Pure simulator ≈ "stream-flavoured". Minimum bar: controller runs as an event-driven operator over a replayable log |
| **Ethical AI** | Right to erasure (GDPR Art. 17; Art. 12(3) one-month response; India DPDP Act 2023 erasure right); deadline compliance; exposure as privacy-risk window; explicit limits of exact unlearning | E1–E4 below: SLA compliance, tamper-evident erasure ledger, reason-coded decisions + auto compliance report, energy/CO₂e of retraining (proportionality). Δ and h treated as normative parameters with sensitivity analysis | Thin if reduced to "deadline met"; the ledger + energy + limits section is what makes it real |

**Ethical-AI metrics (new, in addition to M1–M12):**
- **E1 SLA compliance** = 1 − M3 (target 100% for P5/P6).
- **E2 Audit completeness:** every request has ledger entries {received, scheduled, retrained, verified}; hash chain verifies end-to-end (target 100%; tamper test must be detected).
- **E3 Decision explainability:** every retrain event carries a reason code ∈ {size-threshold, deadline-guard, drift-piggyback, periodic, immediate}; auto-generated compliance report per run.
- **E4 Energy/CO₂e per erased request** via CodeCarbon or a compute-proxy `[VERIFY tool]`; report savings vs P0.
- **Limits section (writing task `[GOAT]`):** exact unlearning covers the model only — not backups, logs, caches, derived datasets, or already-released predictions; Δ is a policy choice derived from, not equal to, the legal text (Art. 12(3) is about *informing* within one month, extendable; Art. 17 says "without undue delay"); h is normative.

## 4. Formal model

**Setting.** S shards; requests arrive at rate λ (requests/day); each targets a uniformly random shard (extended to skewed/Zipf); requests arriving while a retrain runs join the next cycle. An erasure retrain rebuilds only affected shards: cost = c_a + c_s·|affected shards|, duration ρ. Exposure cost = h per request per day pending. **Hard deadline:** erasure complete within Δ of arrival ⇒ the retrain must *start* by T_max = Δ − ρ after the oldest pending request. Drift refreshes arrive at rate μ; each rebuilds all shards on recent data excluding pending deletions and clears all pending requests; its cost is sunk (reported separately).

**Expected shards hit by k requests:** D(k) = S·(1 − (1 − 1/S)^k).

**Unconstrained threshold-k policy (retrain at the k-th arrival of a cycle):**
g(k) = [ c_a + c_s·D(k) + h·k(k−1)/(2λ) ] / (k/λ)  (cost per day; cycle = (k−1)/λ busy + 1/λ idle).

**Closed form (heuristic only):** k* ≈ √( 2λc_a / (h − λc_s/S) ), valid only if h > λc_s/S **and** k* ≪ S. Checked numerically over 198 parameter combos: median relative error vs exact integer optimum ≈ 9%, but up to ~100% when k* is not ≪ S. **Always compute k* by exact numeric minimisation of g(k); use the closed form only as an initial guess/explanation.**

**Worked check (must reproduce in a test):** S=20, c_a=5, c_s=1, λ=2, h=0.5 → g(1..8) = 12.000, 7.200, 5.735, 5.105, 4.810, 4.683, 4.652, 4.683; exact optimum k=7 (≈61% below immediate g(1)=12). Closed form gives 7.07.

**P1 (proposition, proof sketch — Claude Code writes the numerical test; Goat writes the proof).** g is convex in k>0 ⇒ unique real minimiser, integer optimum ∈ {⌊k⌋, ⌈k⌉}. Sketch: g(k) = λc_a/k + λc_s·S·(1−aᵏ)/k + h(k−1)/2 with a = 1−1/S. Here 1/k is convex, (1−aᵏ)/k = (−ln a)∫₀¹ a^{kx}dx is an integral of convex functions of k, and the last term is linear. Numerically verified convex on 324 parameter combos (0 violations); a formal write-up is still needed.

**P2 (to derive — `[GOAT]`).** Policy (k, T_max): a cycle opens at the first pending request and closes at τ = min(Γ_{k−1}, T_max), Γ_{k−1} ~ Erlang(k−1, λ); batch size K = min(k, 1 + N(T_max)). Long-run cost rate = E[cost per cycle] / (E[τ] + 1/λ) by the renewal-reward theorem, with E[τ] = ∫₀^{T_max} P(N(t) < k−1) dt. Extend with drift refreshes: cycle also closes at an Exp(μ) refresh (cost sunk). Validation target: analytic vs simulated rate within 5% (M10).

**C-1 (conjecture / derivation target — `[GOAT]`, do not claim).** Greedy-D rule: retrain when accumulated exposure cost of the pending set ≥ c_a + c_s·|pending shards|, or the deadline guard fires, or a refresh occurs. For c_s = 0 this is the TCP-acknowledgment problem with a maximum-delay constraint, where a greedy rule is known to be 2-competitive (Dooly–Goldman–Scott `[VERIFY exact statement for the max-delay variant]`). For c_s > 0 (shard-coverage cost) derive a bound or find a counterexample. **Fallback if no proof:** report empirical worst-case ratio vs P* including an adversarial-trace search; state plainly that no worst-case guarantee is claimed.

**Offline optimum P\*** (dynamic programme, hindsight, known arrivals/targets/refreshes): dp[j] = min over i<j of dp[i] + c_a + c_s·|shards(i+1..j)| + h·Σ_{m=i+1..j}(t_j − t_m), feasible only if t_j − t_{i+1} ≤ T_max; refresh events add zero-cost resets. Complexity O(n·W), W = max requests inside a T_max window. Unit-test against brute force on small n.

## 5. Policies

| ID | Name | Rule | Role |
|---|---|---|---|
| P0 | Immediate | Retrain the affected shard on every request | Cost upper bound, exposure lower bound |
| P1 | Periodic(T) | Retrain every T; T tuned (incl. monthly) | Cadence used in practice |
| P2 | Size-threshold(k) | Retrain when k pending; k grid-tuned | Tuned batching baseline |
| P3 | Lazy-deadline | Wait until oldest reaches Δ − ρ | Maximum batching |
| P4 | Piggyback-only | Erase only at refreshes | Shows violations without a guard |
| P5 | Proposed-A | k* (exact, from λ̂) + deadline guard | Isolates the threshold contribution |
| P6 | Proposed-B (full) | P5 + drift hold rule | Full method |
| P7 | Greedy-D (new) | "Exposure so far ≥ service cost" + guard | Classical online-delay baseline |
| P8 | Best-fixed-k oracle (new) | Best k chosen in hindsight per trace | Upper bound for any fixed-k policy |
| P\* | Offline optimum | DP in §4 | Benchmark for competitive ratio |

**P6 steps.** (1) On request: add to pending, update λ̂. (2) Slack s = Δ − ρ − age(oldest). (3) If s ≤ 0 → retrain now (hard guarantee). (4) Else if pending ≥ k*(λ̂) → candidate trigger. (5) Estimate refresh hazard μ̂ from a rolling window of inter-refresh times; if 1 − exp(−μ̂·s) ≥ θ → hold. (6) On any refresh: clear all pending, no erasure retrain. (7) On erasure retrain: rebuild only shards containing pending deleted records, clear pending. Tune θ (e.g. 0.9) and ablate it. A refresh that trains on a window excluding old data automatically erases old-record deletions; deletions inside the window require explicit exclusion — M9 must test both.

**Policy interface (prose, for consistency).** A policy receives events (request, refresh, tick) with the current state (pending set, age of oldest, λ̂, μ̂, time) and returns an action: no-op or retrain(set of shards). Policies hold no hidden randomness; estimators live outside policies.

## 6. Architecture and repo layout
Pipeline: **event source (replayable log) → estimators (λ̂, μ̂) + drift detector → controller (policy) → retrain executor (sharded model + cost meter) → ledger + metrics.**

Two execution modes:
- **Simulation mode (virtual time):** retrain cost from the calibrated cost model; used for the full grid.
- **Real-training mode:** actual SISA retraining on real data; used to calibrate c_a, c_s, ρ (regress cost on shards retrained), measure accuracy (M8), erasure correctness (M9), model-fit error (M10). *Calibrate on real runs, then scale in simulation* — this is what makes the grid credible.

```
erasure-scheduling/
  CLAUDE.md  PROJECT_SPEC.md  requirements.txt  pyproject.toml
  configs/            # one yaml per experiment
  src/erasure/
    stream/           # events, event-time loop + watermark, replay source (file; Kafka-compatible), rate estimators, ADWIN wrapper (River)
    models/           # sharded SISA ensemble, learners (LR, HistGB/LightGBM, RF), cost meter
    policies/         # base + P0..P8 + offline DP (P*)
    theory/           # g(k), D(k), k* (exact + closed form), renewal-reward, adversarial trace search
    traces/           # poisson, mmpp, skewed targets, two deadline tiers
    data/             # ACSIncome (folktables), UCI Adult, Covertype
    ledger/           # hash-chained erasure ledger, compliance report
    metrics/          # M1–M12, E1–E4
    experiments/      # run_grid, stats (bootstrap, Wilcoxon, Holm)
    viz/              # figures for the paper
  tests/  app/streamlit_app.py  paper/  results/  docs/
```
**Streaming minimum (non-negotiable):** event time ≠ arrival time; requests may arrive late/out of order (watermark rule documented); the controller is a stateful operator keyed by shard; the same trace can be replayed from a log file. **Stretch `[GOAT]` decision:** Kafka/Redpanda + PyFlink replay job to show the same controller in a real engine.

## 7. Data and traces
| Dataset | Use | Notes |
|---|---|---|
| ACSIncome (folktables) | Primary: real temporal drift across survey years | `[VERIFY]` download/license works in the Claude Code environment |
| UCI Adult | Secondary; injected covariate/label shift | Controlled drift for tests |
| Covertype | Stream benchmark, larger scale | Learner variety |

**Request traces (synthetic; real deletion logs are not public):** Poisson with λΔ ∈ {5, 50, 500}; MMPP bursty at 5× and 20× rate; skewed target shards (Zipf); optional two deadline tiers. `[GOAT]` optional: drive arrival times from a public real event-timestamp dataset for realism `[VERIFY source]`.

**Learners:** logistic regression, HistGradientBoosting/LightGBM, random forest. **Shards S ∈ {5, 10, 20, 50}.** **Δ ∈ {1, 7, 30} days.** **Refresh regimes:** none / rare (< 1 per Δ) / frequent (≥ 1 per Δ). ρ default a small fraction of Δ (e.g. 0.02Δ) in simulation; measured in real mode `[GOAT: confirm]`.

## 8. Experiments
- **Full grid = simulation mode** (cheap): datasets × learners × S × Δ × λΔ × arrival regime × refresh regime × policies P0–P8, **30 seeds**.
- **Validation grid = real-training mode** (reduced): 1–2 datasets, 3 learners, S=20, few configs, 5–10 seeds — calibration + M8/M9/M10.
- **Reporting:** bootstrap 95% CIs; paired Wilcoxon signed-rank with Holm correction; report compute-vs-exposure **Pareto curves** over h (h is normative — never one value only); sensitivity to Δ, ρ, c_a/c_s ratio, λ̂ error (±50%).
- **Metrics:** M1 retrain compute · M2 erasure latency (mean/p95/max) · M3 SLA-violation rate · M4 exposure integral · M5 retrain events (incl. erasure-only) · M6 piggyback rate · M7 competitive ratio vs P\* · M8 accuracy/AUC (final window + prequential) · M9 erasure correctness (rebuilt shards identical to retrain-from-scratch, fixed seed) · M10 model-fit error (analytic vs simulated) · M11 scheduler overhead (< 1% of retrain time) · M12 robustness to ±50% λ error; plus E1–E4 (§3).

**Objectives → success criteria (initial):** O1 M10 ≤ 5% mean · O2 0 SLA violations, max latency ≤ Δ · O3 M1 ≥ 30% below P0 and ≥ 15% below best tuned P1/P2 · O4 ≥ 20% of requests piggybacked and ≥ 15% fewer erasure-only retrains when refreshes ≥ 1 per Δ · O5 mean M7 ≤ 1.2 (worst case reported) · O6 accuracy within 0.5 pp of P0 · O7 ≥ 3 datasets, ≥ 3 learners, 3 arrival regimes + skew, 30 seeds, ≤ 10% degradation under ±50% λ error.

**Hypotheses.** H1: P5/P6 cut M1 by ≥ 30% vs P0 at zero violations (paired Wilcoxon, Holm). H2: P6 has fewer erasure-only retrains than P5 when refreshes ≥ 1 per Δ. H3: exact analytic k* within 15% of simulation-optimal k (Poisson). H4: mean M7 of P6 ≤ 1.2. H5: burstiness raises violations for P1/P2 but not P5/P6. **Failure condition:** if H1 shows < 10% savings in most settings, report it as a negative result and narrow the claim to regimes where batching/piggybacking helps. Never tune thresholds on the evaluation seeds.

## 9. Paper plan
**Working titles:** (a) *Deadline-Aware Co-Scheduling of Erasure Requests and Drift-Triggered Retraining in Streaming Machine Learning* · (b) *When to Forget: Online Batching of Erasure Requests Under Legal Deadlines with Free Refresh Events*.

**Outline → source:** 1 Intro (stakes, gap, contributions) `[GOAT]` · 2 Background & related work (§10) `[GOAT]` · 3 Problem model (§4) · 4 Analysis: g(k), P1, P2, C-1 `[GOAT]` · 5 Policies & estimators (§5) · 6 System/streaming implementation (§6) · 7 Experimental setup (§7–8) · 8 Results: RQ1 savings, RQ2 deadline safety, RQ3 refresh piggybacking, RQ4 near-optimality, RQ5 robustness · 9 Responsible-AI discussion: ledger, energy, limits, normative parameters `[GOAT]` · 10 Threats to validity · 11 Conclusion. `[CC]` drafts 3, 5–8 from artifacts, figures, tables and BibTeX; `[GOAT]` writes 1, 2, 4, 9.

**Required figures:** pipeline diagram; g(k) curve with k* and deadline-capped region; compute-vs-exposure Pareto per policy; cost vs λΔ; piggyback rate vs refresh frequency; competitive-ratio distribution; robustness to λ̂ error; energy saved.

**Honest Q1/Q2 assessment.** Simple, implementable, well-motivated — but as scoped it is a solid applied paper. Q2 is plausible if executed cleanly. Q1 additionally needs: (i) at least P1 + P2 proved and a competitive-ratio result *or* a convincing near-optimality study, (ii) real-system/replay validation with calibrated costs, (iii) strong baselines (P7, P8, tuned P1/P2), (iv) a novelty audit that survives the closest-work list in §10. Without (i) and (iv) aim for the Q2/Q3 tier and treat Q1 as a stretch.

**Venue shortlist — none confirmed; `[VERIFY]` current quartile (Scimago/JCR), scope and review times before choosing.**
- *Stretch (needs theory + system validation):* European Journal of Operational Research · IEEE Transactions on Knowledge and Data Engineering · INFORMS Journal on Computing.
- *Realistic:* Computers & Operations Research · ACM Transactions on Knowledge Discovery from Data · Information Sciences · Future Generation Computer Systems · Journal of Systems and Software.
- *Governance/ethics angle:* ACM Journal on Responsible Computing · AI and Ethics · Computer Law & Security Review.
- *Parallel safety net:* arXiv preprint + a workshop/conference version.

## 10. Related work and references (status as of Dec 2026)

**Closest prior work — novelty risk, read these first `[GOAT]`:**
- Bourtoule et al., *Machine Unlearning* (SISA), IEEE S&P 2021, arXiv 1912.03817 — **verified:** includes analytic comparison of sequential vs batched unlearning (batch of K requests). Credit it; we add deadlines, exposure, drift events, online control.
- K. Z. Liu, *Machine Unlearning in 2024* (blog, Stanford AI Lab) — **verified:** remarks that requests can be batched into periodic retraining within the "undue delay" window. Informal precedent for the piggyback idea; cite and distinguish (we formalise and optimise it).
- ERASER (arXiv 2023; ACM version) — venue `[VERIFY]`.
- SAFE, *Machine Unlearning for Streaming Forgetting* (Shen et al., arXiv 2507.15280, Jul 2025) — **verified;** approximate streaming unlearning, not scheduling.
- *Online Learning and Unlearning* (Hu, Schölkopf, Sanyal, arXiv 2505.08557, May 2025) — **verified.**
- *Mo' Memory, Mo' Problems: Stream-Native Machine Unlearning* (arXiv 2508.10193) — **verified exists;** "deletion-capacity odometer flags learner for retraining" — authors/venue `[VERIFY]`; read for overlap.
- Gupta et al., *Adaptive Machine Unlearning*, NeurIPS 2021 — streaming request setting (**verified via survey**); author list `[VERIFY]`.
- Forget Unlearning (ICML 2023) and ETID (Yang et al., arXiv 2411.17126) — `[VERIFY]` details.

**Online batching-with-delay theory (OR link):**
- Dooly, Goldman, Scott, *On-line analysis of the TCP acknowledgment delay problem*, J. ACM 48(2):243–273, 2001 (STOC 1998) — **verified:** greedy "acknowledge when pending delay = acknowledgment cost" is 2-competitive; includes max-delay variant and an O(n²) offline DP.
- Karlin, Kenyon, Randall, *Dynamic TCP acknowledgment and other stories about e/(e−1)*, Algorithmica 2003 — randomised e/(e−1); title/venue `[VERIFY]`.
- Albers & Bals, *Dynamic TCP acknowledgment: Penalizing long delays*, SODA 2003 — π²/6 deterministic result; authors/venue `[VERIFY]`.
- Azar, Ganesh, Ge, Panigrahi, *Online Service with Delay*, STOC 2017 (pp. 551–563); ACM Trans. Algorithms 17(3), 2021 — **verified.**
- Touitou, *Improved and Deterministic Online Service with Deadlines or Delay*, STOC 2023 — **verified** (optional cite).
- Bhore, Pawłowski, Umboh, *Online TCP Acknowledgment under General Delays*, arXiv 2604.13428 (2026) — **verified; newest and closest theory neighbour** (general *delay* costs; ours has shard-coverage *service* cost + hard deadlines + free events). Read before claiming novelty.
- Classics, `[VERIFY]` all: EOQ (Harris/Wilson); Wagner–Whitin 1958; Scarf (s,S) 1960; renewal-reward theorem (e.g. Ross); joint replenishment.

**Streaming/drift:** River (Montiel et al., JMLR 2021) and ADWIN (Bifet & Gavaldà, SDM 2007) — `[VERIFY]` details; Flink 2015 (optional).

**Legal/ethics (verified Dec 2026 against regulator/EDPB/commission pages and law-firm summaries):**
- GDPR Art. 17: erasure "without undue delay". Art. 12(3): information on action taken "without undue delay and in any event within one month" of the request, extendable if necessary (Goat: confirm "two further months" wording in the text `[VERIFY]`).
- India DPDP Act 2023: right to correction and erasure (believed s.12 `[VERIFY]` against the Act). DPDP Rules, 2025 notified Nov 2025 (gazette date reported as 13 Nov; some sources 14 Nov); phased — data-principal-rights obligations operational ~May 2027 (18 months).
- Energy: Strubell et al. 2019; CodeCarbon — `[VERIFY]`.

**Literature gap statement (status):** two targeted searches found no paper that schedules exact-unlearning retrains under a hard deadline while exploiting drift-refresh events. This is *not* proof of absence — Phase 0 must run a systematic audit (queries: "machine unlearning" × {scheduling, batching, deadline, request arrival, retraining policy, concept drift, continual, streaming, SISA}; dblp/Scholar/arXiv; backward and forward citation chains from the papers above).

## 11. Plan and task board (8 weeks, indicative)

**Phase 0 — audit & decisions (week 1)**
- `[CC]` Scaffold repo, env, config system, test harness, seed/determinism utilities.
- `[CC]` Build `docs/related_work_matrix.md` + BibTeX from §10; run the systematic searches; list every overlap.
- `[GOAT]` Read the six closest papers; write the one-sentence novelty claim and what we do *not* claim.
- `[GOAT]` Choose venue tier and deadlines.

**Phase 1 — core simulator (week 2)**
- `[CC]` Discrete-event simulator, event-time loop, traces (Poisson, MMPP, Zipf, tiers), cost meter, sharded model, P0–P4, metrics M1–M6, M9; ledger v1.
- `[CC]` Cost model module: D(k), g(k), exact k*, worked-check test (§4).
- `[GOAT]` Review assumptions A (§4) — Poisson, uniform targets, ρ handling, hard-deadline semantics.

**Phase 2 — proposed method + benchmarks (week 3)**
- `[CC]` λ̂/μ̂ estimators, P5, P6, P7, P8, offline DP P\* (brute-force test), M7, M10–M12; adversarial-trace search for C-1.
- `[GOAT]` **Derive P1 write-up, P2, and attempt C-1** (highest-thinking task; CC supplies numerical sanity checks).

**Phase 3 — real data and calibration (weeks 4–5)**
- `[CC]` ACSIncome/Adult/Covertype loaders, real SISA training, c_a/c_s/ρ regression, ADWIN refresh stream, M8, M9, M10; replay harness + M11 throughput/latency.
- `[GOAT]` Decide streaming realism: custom event-time engine only vs Kafka/PyFlink demo.

**Phase 4 — full experiments (week 6)**
- `[CC]` Full simulation grid, 30 seeds, stats (bootstrap, Wilcoxon, Holm), all figures and tables, ablations (θ, k, h).
- `[GOAT]` Interpret results; decide what to cut if H1 fails.

**Phase 5 — responsible-AI layer + demo (week 7)**
- `[CC]` Hash-chained ledger + tamper test, reason codes, compliance-report generator, CodeCarbon/compute-proxy energy (E1–E4), Streamlit demo.
- `[GOAT]` Write limits/normative-parameter discussion.

**Phase 6 — paper (week 8+)**
- `[CC]` Draft methods/setup/results from artifacts; LaTeX template, figures, BibTeX, reproducibility appendix, README.
- `[GOAT]` Write intro, related work, theory, ethics discussion; final claims check against results.

**Decisions Goat owns, in order of thinking needed:** (1) novelty sentence vs SISA/Liu/ERASER/SAFE/Mo' Memory · (2) how deep the theory goes (P1+P2 for Q2; plus C-1 for Q1) · (3) Δ/h values and legal wording · (4) streaming realism level · (5) venue tier and timeline · (6) which E-metrics to keep · (7) any scope extension (recommendation: none).

## 12. Risks and kill criteria
| Risk | Mitigation / criterion |
|---|---|
| Novelty overlap with SISA batching, Liu's remark, newer 2025–26 preprints | Phase-0 audit; narrow claim to the combination; drop any claim not backed |
| Savings small in realistic regimes (H1 fails) | Report negative result; narrow to regimes where it helps (§8 failure condition) |
| Poisson/uniform assumptions too clean | MMPP, skew, λ̂-error sweeps; state assumptions in the paper |
| Theory not achieved | Fall back to empirical near-optimality + explicit "no worst-case guarantee" |
| Simulator-only criticism | Real-training calibration + replayable log + optional Kafka/Flink demo |
| Legal over-claiming | Phrase Δ as policy derived from law; have text checked; list limits |
| Scope creep | Scope guard in §1; any new feature needs Goat's approval |

## 13. Definition of done (per task)
Tests pass · config saved · seed fixed · metric definitions match §8 · result reproducible from one command · any new factual claim tagged `[VERIFY]` or sourced · short note appended to `docs/CHANGELOG.md` · next step and any new `[GOAT]` decision flagged.

## 14. Amendments (Dec 2026; details and rationale in `docs/decisions.md`)
- **D1** single retrain executor; deadline guard at Δ − 2ρ (§4 T_max = Δ − ρ superseded). **D2/D7** refreshes run on a separate pipeline and take only requests they finish before the deadline. **D3/D9** deadlines on event time; late arrivals = t_seen + ρ > deadline, reported separately.
- **D10** P5/P6 choose k* by minimising the renewal-reward cost with deadline cap and μ̂ (`theory/renewal.py`); the §4 g(k) rule is kept as the "static" ablation.
- **D11** P* = exact MILP / LP lower bound without capacity (§4 consecutive-batch DP is not the optimum when c_s > 0). M7 ratios are therefore upper bounds on the true ratio.
- **D12** P9 = MLAP OnlTree (Bienkowski et al., ESA 2016), depth 2, with stated adaptations (`policies/mla.py`).
- Novelty audit (`docs/novelty_audit.md`): C1 is the Joint Replenishment Problem; C-1 is not claimable (MLAP results); closest work Wu et al. TNSE 2026, MADLM (Comput. J. 2025).
