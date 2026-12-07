# Demo guide: how to explain the app (about 10 minutes)

## 1. The one-minute story (say this first)
- **Problem.** Users ask for their data to be deleted ("right to erasure"). With a sharded SISA model, the only *exact* way to forget a record is to retrain the shard that holds it. The deletion must finish before a deadline Δ.
- **Tension.** If we retrain on every request, we waste compute. If we wait and batch, compute is cheaper, but the data stays in the model longer (we call this *exposure*) and we risk missing the deadline.
- **Free help.** Separately, drift detection (ADWIN) triggers full model refreshes. A refresh rebuilds every shard without the deleted data, so it erases all pending requests at no extra cost.
- **What we built.** A controller (P5) that decides *when* to retrain. It batches requests up to an optimal size k\*, never misses a deadline (a deadline guard), and waits when a free refresh may arrive first. Every decision is logged in a tamper-evident ledger.
- **Scope.** This is a scheduling layer. We did not invent a new unlearning method or a new drift detector.

## 2. Glossary (keep this open)
| Policy | What it does | Why it is in the demo |
|---|---|---|
| P0 | Retrain on every request | The naive baseline: most compute, least waiting. It has no deadline guard. |
| P2 | Retrain when 10 are pending | A typical fixed rule from practice. It has no guard. |
| P3 | Wait until the deadline guard fires | Maximum batching |
| **P5** | **Ours: optimal k\* + exposure trigger + deadline guard** | The proposed method |
| P7 | Greedy-D: retrain when waiting cost equals retrain cost | A classical online algorithm (from TCP acknowledgment); a strong baseline |
| P9 | MLAP OnlTree | A published online algorithm for this problem family; a strong baseline |

**Table columns:**
- **cost/day** = compute + h × exposure, per day. This is the single score; lower is better.
- **compute** = model units spent on erasure retrains.
- **exposure (req-days)** = the total time deleted data stayed in the model, summed over requests.
- **h** sets how much one request-day of exposure costs. It is a policy choice, not a fact, so we always show results for several values of h.
- **missed deadlines** = the fraction of requests that were not erased before their deadline. It must be 0.
- **max latency (d)** = the longest time any request waited, in days.
- **erasure retrains** = how many retrains we ran.
- **piggybacked** = the share of requests that a drift refresh erased for free.

## 3. Tab by tab

### Simulate
- **What to do.** Leave the defaults, or set Arrivals = `mmpp20` (bursts at 20× the calm rate) and seed 6. Then press **Run**.
- **What to point at (your screenshot run):**
  - P5 has the best cost/day at **9.40**.
  - The two published baselines are close behind: P7 at 9.49 and P9 at 9.86.
  - The fixed batch P2 costs 11.89, and retrain-every-time P0 costs **28.71**. So P5 costs about **⅓ of P0**.
  - All guarded policies have 0 missed deadlines.
- **Pending-requests chart.** The line climbs as requests arrive. It drops to zero when we retrain or when a refresh clears the queue. Tall spikes are bursts.
- **Compliance report (left):**
  - E1 is SLA compliance: the share of deadlines met.
  - E2 is audit completeness: every request has *received*, *scheduled* and *retrained* entries, and the hash chain verifies.
  - E3 gives a reason code for every retrain: size-threshold, deadline-guard, exposure-balance, immediate, periodic, or maturity (P9). Requests cleared by refreshes appear as "piggybacked". This means every decision is explainable.
  - E4 (energy as measured CPU-seconds and the saving vs P0) appears only in the **Real training** reports, because simulation has no real CPU time.
  - The **Limits** section says what exact unlearning does *not* cover: backups, logs, caches and predictions already released.
- **Tamper demo (right).** The ledger shows "chain verified: True". Pick an entry and press **Tamper**; the result turns red and shows where verification breaks. Each entry stores the SHA-256 hash of the previous entry, so editing any past record breaks every later link.
- **Downloads.** You can download the report (JSON) and the full ledger (JSONL) as evidence for an auditor.

### Replay a log
- **What it is.** The same controller runs as a *streaming operator* over a recorded event log. Requests carry an event time and a seen time, and a request can arrive late. The bundled log has bursts and two deadline tiers (some requests have a 1-day deadline).
- **What to point at (your run):**
  - P0 misses **6.1%** of deadlines. It retrains for every request with no deadline guard, so during a burst its queue backs up and short-deadline requests expire.
  - P3, P5 and P7 miss nothing, at about 11.55 cost/day each.
- **Message.** Retraining on every request is *not* automatically safe. The deadline guard is what makes compliance a guarantee.
- **Honest note.** On this log, P5 ties with the other guarded policies. The gain here is safety, not cost.

### Experiment results
- **Scale.** 81 core scenarios × 30 seeds, plus sensitivity grids. Results are tested with paired Wilcoxon and Holm correction.
- **Headline results, said honestly:**
  - **0 missed deadlines** for every guarded policy, in every grid.
  - P5 cuts erasure compute by **≥ 30% vs P0** in 62 of 81 cells (median −59%). It does so in all 54 cells where setup cost is not tiny (c_a ≥ 5); it fails only when retraining is almost free (c_a = 0.5).
  - P5 vs the best *tuned* periodic or threshold rule: median −3.7%. With **two deadline tiers** it is −18%.
  - P5 vs the best fixed k chosen *in hindsight*: median −2.2%, better in 49 of 81 cells. P5 needs no tuning.
  - P5 vs P7 and P9: about a tie.
  - Two hypotheses were not supported: H2 (the refresh hold rule) and H5 (bursts cause violations for P1/P2). The paper reports both as negative results.
- **The figures:**
  - cost vs load (relative to the hindsight-best fixed k);
  - why refreshes and deadlines change the best batch size;
  - the Pareto curve of compute vs exposure as h varies;
  - robustness when the request-rate estimate is off by ±50%.

### Real training
- **Setup.** Real SISA retraining with scikit-learn shards on Adult (LR, HGB and RF), ACSIncome-GA and Covertype, 5 seeds each. Drift refreshes come from River's ADWIN.
- **What to point at:**
  - P5 cut measured erasure CPU time by **70–97%** vs P0 (Adult-LR 72%, Covertype 97%).
  - Accuracy changed by ≤ 0.03 percentage points.
  - There were **0 erasure-correctness failures (M9)**: each rebuilt shard is identical to a retrain from scratch.
  - There were 0 deadline violations, and every ledger chain verified.
  - The cost model fitted on these runs predicts out-of-sample cost within 4.8%. This is why we can trust the large simulation grid.

### How it works
- Show the pipeline: event log → rate estimators (λ̂, μ̂) and drift detector → controller → retrain executor (shards + cost meter) → ledger and metrics.
- Read the four rules aloud. The controller checks them in order on every event:
  1. the deadline guard;
  2. the batch threshold k\*;
  3. the exposure trigger;
  4. otherwise, wait.

## 4. The zip file you downloaded
It is one *run folder* from `python -m erasure.experiments.run_grid --config configs/example.yaml`.
- `config.yaml`: the exact parameters used.
- `meta.json`: the git commit (1a1f891b), the Python version and the platform (Windows 10). This is the reproducibility record.
- `seeds.json`: the random seeds. `tuning.json`: the tuned settings for P1/P2. Tuning used *separate* seeds, never the evaluation seeds.
- `metrics.csv`: one row per seed and policy. `summary.csv`: the averages.
- `reports/`: a compliance report for each policy.
- **Talking point.** Your Windows run gives **exactly** the same numbers as our Linux run (for example, P0 12.11 and P2 4.27 cost/day). The results are reproducible across operating systems.

## 5. Likely questions and short answers
- **"Isn't batching deletions already in SISA?"** Yes. SISA compares batched with sequential unlearning, and we credit it. What we add is a *hard deadline*, an exposure cost, a shard-coverage retrain cost, *free* refresh events, and an online rule close to optimal.
- **"How close to optimal is P5?"**
  - An exact MDP solution puts P5's threshold within 0.10% of the true optimum (median over 36 settings; max 3%).
  - Against the offline hindsight optimum, the mean ratio is about 1.19.
- **"Any weakness?"** Yes. An adversarial trace can fool P5's count trigger: a burst right before a free refresh gives a worst case of 4.15× (P7 reaches at most 2.15×). This is documented. Decision D26 is pending: state the limitation, or gate the trigger.
- **"Why these deadlines?"**
  - GDPR Art. 17 says "without undue delay", and Art. 12(3) gives one month to respond. Δ is a *policy* we derive from the law, not the law itself. [VERIFY final legal wording before the paper]
- **"How do you know the deletion actually happened?"** M9 checks that every rebuilt shard is bit-identical to a retrain from scratch without the deleted records. The ledger records a *verified* entry for each one.
- **"Is h made up?"** h is normative: it is how much the organisation weighs privacy risk against compute. That is why we report the whole Pareto curve over h, not one value.

## 6. Before the demo
- Run `git pull`. The garbled characters ("â€”") in your Windows screenshots are fixed in commit a11c592.
- Start the app with `make demo`, or with `streamlit run app/streamlit_app.py`.
- Pre-run the Simulate tab once, so the cached result appears instantly.
