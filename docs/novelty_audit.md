# Phase 0 novelty audit — findings and repositioning (2026-12-06)

Evidence: `docs/related_work_matrix.md`. Search log at the bottom. This document *recommends*; the novelty sentence and claim set are `[GOAT]` decisions.

## 1. Verdict per contribution

| Claim | Status after audit | Why |
|---|---|---|
| **C1 cost model** (batching under hard deadline, shard-coverage cost) | **Not new as a model.** | `c_a + c_s·|shards|` is the **Joint Replenishment Problem** cost (joint setup + per-item cost; shard = item type). JRP with delay (Buchbinder et al., *Oper. Res.* 2013) and with deadlines (Bienkowski et al., *J. Sched.* 2015) are established. New: the mapping to exact unlearning, exposure as privacy-weighted delay, and uniform/Zipf random targets → D(k). |
| **C2a** g(k) convexity, exact k* | Minor (EOQ-type). | Useful, short proposition; not a headline. |
| **C2b** renewal-reward cost of (k, T_max) policy | Plausibly new in this form; small. | Erlang-capped cycles are standard technique. Gains value only combined with C3. |
| **C2c / C-1** competitive ratio for greedy with c_s > 0 | **Already known (MLAP/JRP literature).** | Online JRP with delay is constant-competitive (Buchbinder 2013); JRP-D too (Bienkowski 2014). **Resolved 2026-12-06:** Bienkowski et al. (ESA 2016, Multi-Level Aggregation) give a constant-competitive algorithm for arbitrary waiting-cost functions incl. deadlines; JRP is the depth-2 case, and exposure-then-deadline is such a function. So O(1)-competitiveness of our problem *without free events* is known. **Do not claim C-1 as new.** What remains open (and could be a small result): the ratio of our specific Greedy-D rule, and the effect of free refresh events on the ratio. Use the known JRP online algorithm as an extra baseline instead. |
| **C3** drift refreshes as free service events + hold rule | **Strongest novelty.** | No unlearning paper found that uses drift/periodic retrains to discharge erasures *with a deadline guarantee or analysis*; MADLM (Comput. J. 2025) combines postponed unlearning with continual-learning updates via RL heuristics; informal mentions in Liu blog and AWS re:Post. OR analogue exists — **opportunity-based maintenance** (Dekker & Smeitink, *EJOR* 1991) and **can-order** JRP — so frame C3 as *bringing opportunistic-service theory to unlearning*, and the new technical object is **batching + hard deadline + exposure + Poisson free opportunities** together. Wozniak et al. 2026 link unlearning→drift in the *opposite* direction (use unlearning to forget old concepts). |
| **C4** stream system + ledger + energy | New as a combination; system-paper value. | Closest systems: ERASER (CCS 2024), FELEMN (TKDE 2025), Wu et al. (TNSE 2026). None has deadline + free refresh + audit ledger. |

**Closest single paper:** Wu et al., *Federated MU with Deletion Scheduling in Cell-Free C-V2X*, IEEE TNSE 2026 — "deletion scheduling under deadline and processing-capacity constraints". Different setting (federated, approximate, network energy, no refresh events, no optimality benchmark), but it kills any claim like "first to schedule unlearning under deadlines". **Full text needed** (paywalled).

**Closest to C3:** Guo, Su, Li, *MADLM* (The Computer Journal 2025) — postpones unlearning tasks to execute them together with continual-learning updates, scheduled by multi-agent RL. Same intuition as our free refresh events, but heuristic: no hard deadline, no cost model, no optimum. C3 must be framed as the first *deadline-safe, analysable* version of this idea. **Full text needed.**

**Also close:** FELEMN (TKDE 2025) — exact unlearning + batching with a guard against "falsely postponing" requests. Need full text to see if the guard is a deadline.

## 2. What we can no longer say
- "First to batch erasure requests" (SISA, FELEMN, ERASER).
- "First to schedule unlearning under deadlines" (Wu et al. TNSE 2026; MUTE 2026).
- "First connection between unlearning and concept drift" (Wozniak et al. 2026 claim it).
- Any competitive-ratio result for the shard-coverage cost as a new theorem, until checked against JRP literature.

## 3. Candidate novelty sentence (draft for Goat)
> We give the first scheduling model for **exact** machine unlearning that treats drift-triggered retrains as **free, randomly arriving service opportunities**, and derive and evaluate a deadline-safe online policy that batches erasure requests under a joint-replenishment cost while exploiting those opportunities — with closed-form renewal-reward cost, an offline optimum, and a replayable streaming implementation.

Not claimed: new unlearning algorithm, new drift detector, worst-case guarantees beyond those inherited from JRP.

## 4. What it takes to be a strong Q1/Q2 paper (recommendation)

Honest read: the application is new and well-motivated; the OR core is a known problem class. Q1 is reachable only if the **theory centres on the free-opportunity + deadline combination**, not on EOQ/greedy results reviewers will recognise.

**Theory package (Goat, CC supplies numerics):**
- **T1 (main theorem target):** For Poisson requests and Poisson refresh opportunities (rate μ), derive the long-run cost of the (k, T_max, hold-θ) policy in closed form by renewal-reward, and prove the optimal stationary policy (MDP on (n pending, age of oldest)) has a **threshold/hold structure**. A structural-optimality result is what EJOR/C&OR reviewers want.
- **T2:** Convexity of g(k) and uniqueness of k* (short; already numerically confirmed).
- **T3 (adversarial side, mostly cited):** reduce to online JRP with delay + deadlines; inherit O(1) competitiveness; show what free events do to the ratio (do free services break or preserve the greedy bound?). A small, clean result here is enough.

**Baselines to add (CC):** **P9 = online JRP algorithm** (Buchbinder et al. 2013 primal-dual) and Bhimaraju et al. (EJOR 2025) dynamic batching. Without these, OR reviewers will reject.

**Evidence package (CC):** calibrated real-training costs; MMPP + Zipf; 30 seeds; competitive ratio vs P*; ablation of θ; λ̂ error sweeps.

**Venue fit (still `[VERIFY]` quartiles):** EJOR published Bhimaraju et al. 2025 on online batching with economies of scale, and Dekker & Smeitink 1991 on opportunity-based maintenance → **EJOR or Computers & OR is the natural Q1 target** for the theory framing. TKDE (published FELEMN) for a systems framing. Choose one framing; writing for both weakens the paper.

## 5. Next actions
- `[GOAT]` Read A1 (TNSE 2026), A10 (MADLM), A3 (FELEMN), Wozniak 2026, Dekker & Smeitink 1991, Buchbinder 2013. Approve/edit the novelty sentence (§3). Decide framing: OR (EJOR/C&OR) vs systems (TKDE).
- `[GOAT]` Decide whether C-1 is dropped in favour of T1 (recommended).
- `[CC]` ~~Resolve whether known theory covers delay + hard deadline jointly~~ — done: yes (MLAP, ESA 2016). Remaining classics still to fetch.
- `[CC]` After approval: update PROJECT_SPEC §2, §4, §5 (P9), §10 to match.

## Search log
- arXiv API, 2026-12-06: `all:"machine unlearning" AND all:<term>` for 16 terms (scheduling, batching, batch, deadline, request arrival, retraining policy, concept drift, continual, streaming, SISA, online, queue, cost, delay, periodic retraining, compliance); 273 unique papers; regex screen for scheduling/deadline/arrival/drift/queue signals. Script: `tools/lit_search/arxiv_sweep.py`.
- OpenAlex, 2019+: 11 queries × 50 results (445 unique). Script: `tools/lit_search/openalex_sweep.py`. Surfaced A1 and A5.
- Semantic Scholar forward citations: all citers of ERASER, OLU, Mo' Memory, SAFE; all 1,854 citers of SISA (complete as of 2026-12-06). Surfaced A3, A6, A10.
- Web search (≈12 queries): unlearning × {scheduling, batching, deadline, drift, lazy/deferral, compliance SLA}; online batching × {deadlines, submodular, free service}; opportunity-based maintenance; JRP.
- Not yet done: dblp venue sweeps (CCS/S&P/USENIX/KDD/VLDB/SIGMOD 2023–26), Google Scholar (no API), backward citation chains of A1/A3.
