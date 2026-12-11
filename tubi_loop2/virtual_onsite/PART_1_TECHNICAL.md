# Virtual onsite Part 1 — two technical interviews with engineers

The description is sparse: "two technical interviews with engineers from the
team." For a Staff/Principal MLE onsite that almost always means some mix of:

1. **ML system design** (highest probability, often one full interview).
2. **Applied ML problem solving or a coding/implementation deep-dive** (the second
   technical interview, sometimes a continuation of the first-stage coding).
3. **Code walkthrough or debugging** of a model or pipeline, and a deep-dive on your
   own past technical work.

Prepare all three. The system design framework below is the one to drill hardest.

---

## Format A — ML system design (drill this most)

Open-ended: "design the ML system for <Tubi surface>." You lead; they probe. Use a
fixed skeleton so you never freeze, and narrate trade-offs the whole way.

> Hands-on backing: `../projects/` has runnable prototypes for the recommender with
> cold start, the retrieval-then-ranking funnel, bandit exploration, a calibrated
> CTR model, a from-scratch two-tower deep retriever (numpy and PyTorch) and a
> full pipeline lifecycle with drift monitoring. Having built them means you can
> discuss the funnel, cold start, nDCG, two-tower in-batch negatives and
> deployment from real numbers, not slides. Build them before this round.
> `../projects/JD_ALIGNMENT.md` maps the Tubi Toronto job description to each
> artifact and tells you how to lead the depth for that role.

### The 7-step skeleton

1. **Clarify and scope (3 to 5 min).** What is the goal, the user surface, the
   business metric? Scale (titles, users, QPS)? Latency budget? Batch or real-time?
   What data exists? Online constraints (ads, regions, device mix)? Write the
   assumptions down.
2. **Frame as an ML problem.** What are we predicting or optimizing? Ranking,
   retrieval, classification, regression, bandit? Define the label and how you get
   it (implicit feedback, logging, delayed labels).
3. **Metrics.** Offline (nDCG, Recall@K, PR-AUC, calibration) and online (watch
   time, completion rate, retention, ad revenue, next-day return). Name the
   offline-online gap risk up front.
4. **Data and features.** Sources, logging, feature store, online/offline parity,
   point-in-time correctness. User, item, context and interaction features.
5. **Model.** Start simple (popularity, logistic, GBM), then the real design
   (two-tower retrieval plus a ranker). Candidate generation then ranking funnel.
   Justify each choice against a simpler alternative.
6. **Serving and scale.** ANN index (FAISS, ScaNN, HNSW) for retrieval, feature
   fetch latency, caching, model server, fallback path, cold start handling.
7. **Evaluation, experimentation and iteration.** A/B or interleaving, guardrail
   metrics, staged rollout, monitoring and drift, retraining cadence, exploration.

End every design by naming the top two risks and what you would build next.

### Tubi surfaces to pre-design (rehearse each in 10 min)

- **Homepage personalization.** Row selection and within-row ordering, real-time
  session signals, two-stage funnel, cold start for new titles, ad-load constraints.
- **Up-next autoplay.** Session-based sequential model (SASRec-style), low-latency
  single-item ranking, "binge vs explore" trade-off.
- **Search.** Query understanding, semantic plus lexical hybrid retrieval, ranking,
  typo and sparse-query handling.
- **Ad CTR / ad-pod assembly** (Tubi is ad-supported). CTR prediction, pacing,
  frequency capping, revenue vs experience trade-off.
- **New-title cold start.** Content-embedding fallback in the item tower, forced
  exploration slots, Thompson sampling, graduation criteria.

For each, know: label, features, baseline, real model, offline and online metric,
scale bottleneck, cold start, A/B plan.

### LLM-flavored design (your lead expertise, be ready to pitch it)

If asked where modern LLM/agent work fits at Tubi, have a grounded answer: catalog
metadata enrichment and auto-tagging, synopsis and thumbnail generation, search
query understanding, content moderation and safety, an internal agentic analytics
or developer tool. For each, carry the eval story: how you would measure quality,
guard against hallucination and catch regressions. This is your differentiator;
connect it to your Project Helix and eval-framework work.

---

## Format B — applied ML problem solving or coding deep-dive

Could be a harder version of the first-stage coding round, or a verbal "how would
you approach this" on a messy applied problem. Prepare to:

- Reason about a dataset you have not seen: what to check, how to validate, how to
  avoid leakage. The coding-round `CODING_PLAYBOOK.md` checklists apply directly.
- Discuss a model you would build end to end, with the trade-offs, not just the
  final architecture.
- Handle "make it faster / cheaper / more scalable" follow-ups: vectorization,
  approximate methods, caching, distillation, quantization, batching.
- Implement or sketch a core piece if asked (a metric, a sampler, a feature
  transform, an eval harness). The loop-1 from-scratch drills (`../../prep_days/`)
  cover the common asks.

---

## Format C — past-work deep-dive and debugging

Engineers often probe your real projects hard. Prepare 2 to 3 technical deep-dives
(these overlap the retrospective story bank, but engineers want more depth on the
how):

- The architecture and why, the alternatives you rejected, the hardest bug, the
  scale bottleneck, what you measured, what you would change now.
- Be ready to draw the system and defend specific decisions under "why not X."
- If handed code or a pipeline to review, use the baseline-critique checklist from
  the coding round: leakage, metric, validation, reproducibility, scale.

---

## Engineer-audience habits

- **Peer, not pitch.** Engineers want depth and honesty, not polish. Admitting a
  real limitation builds trust.
- **Draw it.** Boxes and arrows. Narrate data flow.
- **Quantify.** Latency, QPS, data size, model size, metric deltas. Numbers signal
  you actually shipped it.
- **Trade-offs continuously.** Every choice has an alternative; name it.
- **"At 10x" unprompted.** Where it breaks and what you would change.
- **Collaborate on the probe.** When they push, think with them out loud rather than
  defending. "Good point, if that assumption fails I would..."

---

## Prep checklist

- [ ] Rehearse the 7-step design skeleton until it is automatic.
- [ ] Pre-design the 5 Tubi surfaces above, 10 min each, out loud.
- [ ] Write the LLM-at-Tubi pitch with the eval story.
- [ ] Prepare 3 past-work technical deep-dives with diagrams and numbers.
- [ ] Drill "why not X" defenses for each past-work decision.
- [ ] One mock design (45 min) with Claude as interviewer on a surface you did not
      pre-rehearse.
