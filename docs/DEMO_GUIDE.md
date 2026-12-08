# Demo guide: how to present the dashboard (about 10 minutes)

Start it with `make demo` (or `streamlit run app/streamlit_app.py`). Open each tab once before the audience arrives so its results are cached.

## 1. Overview (1 min) — the story
- **Read the three sentences aloud.** They are the whole problem:
  - people can ask for their data to be deleted, and the law sets a deadline;
  - exact deletion from a model means retraining a shard;
  - our controller decides *when* to retrain.
- **The four numbers:**
  - **0** deadlines missed;
  - **59%** less compute than retraining on every request (median over 81 scenarios);
  - **0.10%** from the true optimum (median);
  - **70–97%** less CPU in real retraining.
- **"Where each course shows up"** is your map for the next tabs.
- **The honest headline at the bottom:** always on time, no tuning, near-optimal, auditable. Say it before anyone asks about savings.

## 2. Live demo (3 min) — the part people remember
1. Click **Burst of requests**, then **Play**. Two lanes run side by side on the *same* stream:
   - retrain-on-request (top) fires dozens of grey lines;
   - our method (bottom) waits, collects the burst, and retrains a few times.
   - Point at the counters: compute spent is about 528 vs 131, and deadlines missed is 0 for both.
2. **How to read the chart:**
   - grey area = requests waiting;
   - vertical line = a retrain, coloured by *why* it happened;
   - green band = a drift refresh, which erases everything waiting for free;
   - red cross = a missed deadline.
3. Under **Why did our method retrain here?**, pick a line. Read the sentence, e.g. "43 requests were waiting, the optimal batch size, so retraining now is cheapest."
4. Click **Drift refresh arrives**. Many requests disappear inside the green bands without a retrain: that is the free erasure.
5. Click **Urgent deadlines**. Retrain-on-request now **misses 3.4%** of deadlines (red crosses), because its queue backs up. Ours misses none, because of the deadline guard.
   - Many lines here are red ("deadline guard"): the guard is doing its job.
6. Optional: tick "Also show Greedy-D" under Advanced settings. It behaves almost like ours, which is the honest comparison.

## 3. Stream Processing (1.5 min)
- **Event time vs arrival time:**
  - 12% of requests reach us late, and the legal clock starts when the user *filed* the request;
  - retrain-on-request misses 7.8%, ours 0%;
  - 0.2% arrived too late for anyone to meet the deadline, and these are reported separately.
- **Bursty arrivals:** the rate changes sharply. The controller re-estimates it over the last half-day.
- **Replay:** the same controller code processes a recorded log event by event. You can upload your own `.jsonl` log.
- **ADWIN:** drift detections per real dataset (Covertype drifts a lot: about 112 refreshes).
- **Speed:** decisions take microseconds; a retrain takes seconds.

## 4. Operations Research (2 min)
- **Cost curve:** move "Refreshes per day μ" from 0 to 0.3. The best batch size k\* jumps from 7 to 13: when free refreshes are likely, waiting pays.
  - Then move Δ down to 1. The deadline caps the batch.
  - This is the exact renewal-reward formula from the paper.
- **Gap to optimum:** dark bars (ours) are tiny, a median 0.10%. Light bars ignore refreshes and can be up to 115% worse.
- **Against a schedule that knows the future:** a mean ratio of 1.20 for ours vs 1.27 for Greedy-D and MLAP. 1.0 would be perfect hindsight.
- **Trade-off:** every point is one value of h. The batching rules sit on the same curve.
- **Worst case:** say it plainly. A burst just before a free refresh can fool our count trigger (4.15×). We claim no worst-case guarantee.

## 5. Ethical AI (1.5 min)
- **Deadlines:** 3.4% vs 0%. Retraining immediately is not automatically compliant.
- **Ledger:**
  - each block shows its hash and the previous block's hash;
  - press **Tamper**: the block turns red ("altered") and every later block turns orange ("after break");
  - "Chain verified: False — breaks at entry #2";
  - **Reset** restores it.
- **Compliance report:** this is what an auditor gets: SLA compliance, latency, chain verified, a reason for every retrain. JSON and JSONL downloads.
- **Energy:** measured CPU as a percentage of retrain-on-request. Waiting until the deadline uses even less CPU, but keeps data in the model longest: that is the trade-off.
- **Limits:** the deployed model only, Δ is a policy choice, h is a value judgement.

## 6. Novelty & evidence (1 min)
- **Our claim** (green box).
- **The matrix:** no earlier work has the "drift refresh = free erasure" column together with a hard deadline and an optimality analysis.
  - Point out the "evidence" column: three rows are abstract-level only, and we say so.
- **What we do not claim:** batching and deadline scheduling exist already.
- **Claims and evidence:** orange rows are results that did *not* hold up (tie with online rules, small margin over tuned baselines, worst case). Showing them is what makes the green rows credible.

## Likely questions
- **"Isn't batching in SISA already?"** Yes. We add the deadline, exposure cost, free refreshes, and an analysable online rule (see the matrix).
- **"So why not just use Greedy-D?"**
  - It's essentially tied on cost. Our rule adds an explicit optimal batch size from the cost model, so it adapts to refresh rates and is near the MDP optimum.
  - Greedy-D has the better worst case.
  - Either way, the deadline guard and the ledger are what make it compliant.
- **"Is the deletion real?"** Yes. In real retraining, every rebuilt shard was checked: 0 records left after erasure (M9).
- **"Where does the deadline come from?"** GDPR Art. 17 says "without undue delay", and Art. 12(3) says to respond within one month. Δ is a policy derived from these, not the law itself.
- **"Is h made up?"** It's a value judgement, which is why the trade-off chart shows the whole range.
