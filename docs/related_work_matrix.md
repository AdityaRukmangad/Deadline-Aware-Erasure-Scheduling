# Related-work matrix (Phase 0 novelty audit, 2026-12-06)

Evidence level: **A** = abstract + metadata retrieved from arXiv/OpenAlex/Semantic Scholar on 2026-12-06; **F** = full text read; **S** = search-snippet only (not yet read — treat as `[VERIFY]`). No row is from memory.

Column key: **Exact** = exact unlearning (retrain) · **Stream** = requests arrive over time · **Batch** = groups requests · **DL** = hard deadline · **Exp** = exposure/delay cost · **Cov** = shard/item-coverage service cost · **Free** = external retrains used as free erasure · **Opt** = optimality/competitive analysis.

## A. Unlearning — scheduling / timing / batching (highest overlap risk)

| # | Paper | Venue | Ev. | Exact | Stream | Batch | DL | Exp | Cov | Free | Opt | Overlap & how we differ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | Wu, Wu, Du, Wu, Qu — *Federated MU with Deletion Scheduling in Cell-Free C-V2X* | IEEE TNSE 13 (2026) 12486–12501 | A | ✗ (Fisher corrective) | ✓ | ? | **✓** | ? | ✗ | ✗ | heuristic "Proposed Timing" | **Closest by wording:** "MU execution as deletion scheduling under deadline and processing-capacity constraints". Differs: federated/approximate, network-energy objective, no drift refresh, no shards, no optimality benchmark. **Must cite + read full text.** |
| A2 | Hu et al. — *ERASER* | ACM CCS 2024, 3883–3897 | A | mixed | ✓ | ✓ (deferred batch) | ✗ | ✓ (names "undesirable exposure") | ✗ | ✗ | ✗ | Chooses unlearning timing vs inference latency; postpones only when certified output-consistent. No deadline, no cost-optimal threshold, no refresh. |
| A3 | Wang et al. — *FELEMN* | IEEE TKDE 37(12) 2025, 7169–7183 | A | ✓ (feature-level) | ✓ | **✓ ("two batching mechanisms")** | ✗? | ✓ (privacy risk of "falsely postponing") | partial (feature partitions) | ✗ | "grounded on theoretical analysis" | Exact + batching to cut execution frequency. **Read full text:** check whether batching rule has a deadline or cost model. |
| A4 | Bourtoule et al. — *Machine Unlearning (SISA)* | IEEE S&P 2021 | A (+spec: F) | ✓ | ✓ | ✓ (batch-K analysis) | ✗ | ✗ | ✓ (shards) | ✗ | analytic expected cost | Fixed batch K; no deadline, exposure, online rule, refresh. |
| A5 | Ding, Huang, Dong — *MUTE* (agent networks) | arXiv 2607.28829 (2026) | A | ✗ | ✓ | ? | **✓** ("response deadline") | ✗ | ✗ | ✗ | ✗ | Schedules further erasure under uplink budget + deadline; RL agents, influence echo. Different problem; cite. |
| A6 | Ding, Huang — *Structuring and Merging Deletion Demands on CKMs* | arXiv 2610.22589 (2026) | A | ✓ (ledger-block exact) | ✓ | **✓ (merges pending demands)** | ✗ | ✗ | ✓ (blocks) | ✗ | greedy within 1+ln Q | Merge-pending-demands with coverage cost, wireless maps. Shows "merge pending deletions" is being studied in other domains. |
| A7 | Wang et al. — *DynFrs* | ICLR 2025 | A | ✓ (RF) | ✓ | lazy tags | ✗ | ✗ | ✓ (trees) | ✗ | ✗ | Lazy deferral inside a model; no timing policy. |
| A10 | Guo, Su, Li — *Efficient unlearning for data security in deep learning systems* (MADLM) | The Computer Journal 68(9):1197–1207, 2025 | A | ? | ✓ | **✓ (postpones unlearning tasks for combined execution with continual-learning updates)** | ✗ | ✗ | ✗ | **partial** — combines unlearning with ongoing learning updates | ✗ (MARL heuristic) | **Closest to C3.** Differs: multi-agent RL scheduler, no hard deadline/guarantee, no cost model, no optimum, no drift-triggered refresh semantics. **Must cite; read full text.** |
| A8 | K. Z. Liu — *Machine Unlearning in 2024* (blog) | Stanford AI Lab blog | spec-verified | — | — | ✓ (informal) | "undue delay" | ✗ | ✗ | ✓ (informal) | ✗ | Informal precedent for piggybacking on periodic retraining. |
| A9 | AWS re:Post answer on DSR deletion | practitioner Q&A | S | ✓ | — | ✓ (monthly/quarterly window) | — | — | — | ✓ (informal) | ✗ | Evidence that "fold deletions into scheduled retrain" is industry practice — motivates P1 baseline. |

## B. Unlearning — streaming / online / sequential requests (method papers, not scheduling)

| # | Paper | Venue | Ev. | Note |
|---|---|---|---|---|
| B1 | Shen et al. — *Machine Unlearning for Streaming Forgetting* (SAFE) | arXiv 2507.15280 (2025) | A | Approximate streaming unlearning, O(√T+V_T) regret. No scheduling. |
| B2 | Stewart — *Mo' Memory, Mo' Problems: Stream-Native MU* | arXiv 2508.10193 (2025), single author | A | Certified online unlearning, O(ln T) regret, deletion capacity; "extend lifespan before expensive retraining". Retrain trigger = capacity exhausted, not cost/deadline. |
| B3 | Hu, Schölkopf, Sanyal — *Online Learning and Unlearning* | arXiv 2505.08557 (2025) | A | OLU algorithms on OGD; regret. No scheduling. |
| B4 | Gupta et al. — *Adaptive Machine Unlearning* | NeurIPS 2021 (arXiv 2106.04378) | A | Adaptive deletion sequences; attack on SISA. Relevant to threats-to-validity (adaptive requesters). |
| B5 | Cianfarani, Cohen — *Modeling Deletion Requests in MU* | arXiv 2610.04310 (2026) | A | Strategic/collective requesters change model behaviour. **Not** scheduling (was a false alarm). Cite for request-model assumptions. |
| B6 | Wozniak, Klonowski, Maczynski, Krawczyk — *Unlearning-based sliding window under concept drift* | arXiv 2603.14484 (2026) | A | Uses unlearning *for* drift handling (reverse direction of our C3). Claims first MU–drift link → we must position relative to it. |
| B7 | Yang et al. — *ETID* | arXiv 2411.17126 | A | Ensemble + distillation unlearning; business value. Method, not scheduling. |
| B8 | Lin, Ding, Duan, Huang — *Governing AI Forgetting: Auditing for MU Compliance* | arXiv 2602.14553 (under review IEEE TMC) | A | Auditor–operator game. Relevant to ethics/ledger section. |
| B9 | Ye — *Can You Delete a Year of Market Data?* | arXiv 2609.26242 (2026) | A | Rolling-window exact-retrain oracles; window deletion. Supports M9 design (oracle check). |
| B10 | Jayraj, Sahoo, Mittal — *Exact Unlearning After Data Curation* | arXiv 2610.33426 (2026) | A | Deletion budget/retention contract. Background. |

## C. Online batching-with-delay / deadlines theory (OR link)

| # | Paper | Venue | Ev. | Relevance |
|---|---|---|---|---|
| C1 | Dooly, Goldman, Scott — *On-line analysis of the TCP acknowledgment delay problem* | J. ACM 48(2):243–273, 2001 | A (meta) | c_s = 0 special case; greedy 2-competitive. |
| C2 | Buchbinder, Kimbrel, Levi, Makarychev, Sviridenko — *Online Make-to-Order JRP: Primal-Dual Competitive Algorithms* | Operations Research 61(4):1014–1029, 2013 | A (meta) | **Our cost c_a + c_s·|shards| is exactly JRP (joint + per-item cost; shard = item). Delay-cost version.** |
| C3 | Bienkowski, Byrka, Chrobak, Dobbs, Nowicki, Sviridenko — *Approximation algorithms for JRP with deadlines* | J. Scheduling 18(6):545–560, 2015 | A (meta) | JRP with hard deadlines. |
| C4 | Moseley, Niaparast, Ravi — *Online JRP with Holding and Backlog Costs* | SODA 2025 (arXiv 2410.18535) | A | States constant-competitive results for make-to-order (Buchbinder) and make-to-stock w/ hard deadlines (Bienkowski 2014). |
| C5 | Azar, Lewkowicz — *Online JRP with Arbitrary Holding and Backlog Costs* | SODA 2026 | A | 16-competitive multi-item JRP with arbitrary request-dependent holding/backlog costs (soft deadlines). |
| C5b | Bienkowski, Böhm, Byrka, Chrobak, Dürr, … — *Online Algorithms for Multi-Level Aggregation* | ESA 2016 (LIPIcs) | A | **Resolves the C-1 question.** JRP = MLAP on depth-2 trees; constant-competitive algorithm "works for arbitrary waiting cost functions, including the variant with deadlines". Linear exposure until Δ then +∞ is such a function ⇒ O(1)-competitiveness for our adversarial problem (without free events) is **known**. Exact constant for depth 2 `[VERIFY in full text]`. |
| C6 | Dinitz, Fineman, Umboh — *Learning-augmented nonclairvoyant JRP-D* | arXiv 2511.16094 | A | Predictions in JRP-D; analogue of our λ̂/μ̂ estimators. |
| C7 | Azar, Ganesh, Ge, Panigrahi — *Online Service with Delay* | ACM TALG 17(3), 2021 (STOC 2017) | A (meta) | General framework. |
| C8 | Touitou — *Improved and Deterministic Online Service with Deadlines or Delay* | STOC 2023, 761–774 | A | O(log n) deterministic on general metrics; deadlines *or* delay (not combined). |
| C9 | Albers, Bals — *Dynamic TCP Acknowledgment: Penalizing Long Delays* | SIAM J. Discrete Math 19(4):938–951, 2005 | A (meta) | Max-delay objective. (Spec said SODA 2003 — journal version found; conference version `[VERIFY]`.) |
| C10 | Bhore, Pawłowski, Umboh — *Online TCP Acknowledgment under General Delays* | APPROX/RANDOM 2026 (arXiv 2604.13428) | A | Greedy 2-competitive for submodular delay costs. Delay side, not service side. |
| C11 | Lu, Ren, Liu — *Online Covering with Maximum Delay under Subadditive Service Costs* | arXiv 2609.32675 (2026) | A | **Subadditive service cost** (our coverage cost is submodular ⇒ subadditive): deterministic 2, randomised e/(e−1) — but *max-delay* objective, not sum-delay + deadline. |
| C12 | Lu, Ren, Liu, Tang — *Online Multi-Level Aggregation with Maximum Delay* | arXiv 2608.06796 (2026) | A | Submodular service costs, max delay. |
| C13 | Lu, Ren, Liu, Tang — *Online Service with Per-Batch Maximum Delays* | arXiv 2608.18577 (2026) | A | Metric version. Background. |
| C14 | Harada, Kawase, Sumita — *Simultaneous Competitive and Regret Guarantees for TCP Ack* | arXiv 2610.13571 (2026) | A | Expert-combining with (2+ε) guarantee — template for a learning-augmented P6. |
| C15 | Bhimaraju, Etesami, Varshney — *Dynamic Batching of Online Arrivals to Leverage Economies of Scale* | **EJOR** 328(3):749–761, 2025 | A | Offline DP = shortest path (like our P*); online competitive for general processing costs. Snippet says per-sample deadlines listed as open direction `[VERIFY in full text]`. **Shows EJOR publishes exactly this problem class.** |
| C16 | Schiavo — *Sharp Additive Bound for Threshold Rule in Repeated Rent-or-Buy* | arXiv 2611.06955 | A | Additive regret of threshold rule under piecewise-constant growth ≈ our rate changes (MMPP). |

## D. Opportunistic / free-service OR (link for C3 "free refresh events")

| # | Paper | Venue | Ev. | Relevance |
|---|---|---|---|---|
| D1 | Dekker, Smeitink — *Opportunity-based block replacement* | EJOR 53(1):46–63, 1991 | A (meta) | **Classical analogue of our free refresh events:** maintenance done at randomly arriving opportunities. Must cite; our novelty = opportunities + batching + hard deadline + exposure. |
| D2 | Dekker, Smeitink — *Preventive maintenance at opportunities of restricted duration* | Naval Res. Logistics 41(3):335–353, 1994 | A (meta) | Same line. |
| D3 | Johansen, Melchiors — *Can-order policy for periodic-review JRP* | J. Oper. Res. Soc. 54(3):283–290, 2003 | A (meta) | Can-order = "if one item triggers, opportunistically include others" ≈ our shard piggyback logic. |
| D4 | Kayış, Bilgiç, Karabulut — *Can-order policy for two-item stochastic JRP* | IIE Transactions 40(1):84–92, 2008 | A (meta) | Stochastic JRP. |

## E. Still to retrieve (`[VERIFY]`)
- Full texts of A1, A3 (paywalled — need institutional access via RVCE), A5.
- Xing et al., *Federated unlearning strategy for IoV based on spatiotemporal-aware scheduling*, Computer Networks 291 (2026) 112854 — metadata only, no abstract.
- Karlin–Kenyon–Randall (randomised e/(e−1)); EOQ (Harris 1913); Wagner–Whitin 1958; Scarf 1960; Ross (renewal-reward); River (JMLR 2021); ADWIN (SDM 2007); Strubell 2019; CodeCarbon — not yet looked up.
- Legal texts (GDPR Art. 12(3), 17; DPDP Act s.12) — eur-lex now reachable; Goat to confirm wording.
