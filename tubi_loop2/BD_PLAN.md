# Tubi ML Breadth and Depth, loop 2, prep plan

**Format:** 60 min, verbal only, no coding, with a Tubi MLE or engineer.
**Breadth:** core ML (classical algorithms, DL fundamentals, model evaluation).
**Depth:** your area of expertise plus reasoning through complex ML problems.
**Target:** stage-1 rounds in the week of Mon Feb 1, 2027. See `SCHEDULE.md` for
the dated calendar that maps each Day N below to a real date (B&D runs in parallel
with the coding plan).
**Daily budget:** ~30 to 45 min, in parallel with the coding plan.

---

## Strategy in one paragraph

You have production ML intuition; this round tests whether you can articulate it
with trade-offs and survive follow-ups. Most candidates recite definitions. The
staff signal is "we did X in production, here is why we chose Y over Z, here is
what breaks at 10x." Build short verbal notes per topic, drill saying them out
loud in 60 seconds, go deep on the four depth tracks, and finish with verbal
mocks. Talk out loud during prep. Reading silently does not build the muscle.

---

## Depth: four tracks, and how to sequence them live

The brief says depth is "your area of expertise." You picked four. In a 60-minute
round the interviewer picks the depth based on how you frame your background, so
prepare all four and steer deliberately:

1. **LLM / agents / eval** (lead with this). Your current work (Project Helix
   instrumentation, Dev CLI, agentic-analytics) is the most authentic expertise and
   the hardest to fake under follow-ups. Open here when asked "what do you want to
   go deep on."
2. **Recsys and ranking** (domain match). Tubi is a streaming catalog. Even if you
   lead with LLM work, bridge to recsys because it is the house problem. Be ready
   for "design our homepage recommender."
3. **Production ML lifecycle** (your day job). Feature stores, online/offline,
   drift, retraining, rollout. Strong staff signal and always relevant.
4. **Experimentation and causal** (the differentiator). A/B pitfalls, interleaving,
   CUPED, off-policy eval. Few candidates handle this well; it reads as senior.

Steer rule: answer the asked question, then offer the interviewer a fork. "I can go
deeper on the eval framework or on how we served it, your call." That signals
breadth and gives them agency.

---

## Staff-level verbal habits (drill before every mock)

1. **Structure the answer.** Two-sentence definition, when used, two trade-offs,
   one production gotcha, then offer depth. 30 to 60 seconds.
2. **Always name two alternatives.** "X when data is plentiful, Y when labels are
   scarce." Trade-offs are the signal.
3. **Reach for a real story.** One per topic minimum. "We shipped X for Y; the hard
   part was Z."
4. **Bridge to scale.** "At Tubi scale this needs..." even when not asked.
5. **Pre-empt the follow-up.** End with the nuance you know they will probe.
6. **Be comfortable with 'I have not used X'.** Then reason from first principles.
   Bluffing is the fastest no-hire.
7. **Math sketch, not derivation.** Know the formula and what each term means. Do
   not derive on a verbal whiteboard; it burns your time.

---

## Note template (one per topic, in `bd_notes/<topic>.md` or a personal doc)

- What it is (1 sentence)
- When and why used (2 to 3 bullets)
- Trade-offs vs the nearest alternative
- Math sketch (formula plus what each term means)
- Production gotcha (1 bullet)
- Tubi or recsys connection (1 bullet)
- My story (1 paragraph from real work)
- Likely follow-ups (3 bullets)

The note is your verbal script. Practice saying it in 60 seconds with a timer.

---

## Phase 1 — Breadth: classical algorithms (Days 1 to 4)

The brief names classical algorithms explicitly. Make these easy fluency. Drill
articulation, not new learning.

### Day 1 — Major categories and model families
- [ ] Supervised, unsupervised, semi-supervised, self-supervised, reinforcement,
  anomaly. One Tubi example each.
- [ ] Linear and logistic regression, Naive Bayes, SVM, KNN: the one-line "when I
  reach for this." Older methods come up for breadth.
- [ ] Verbal drill: "Walk me through the major flavors of ML and when you use each."
  90 seconds.

### Day 2 — Trees and ensembles
- [ ] Single tree, bagging (random forest), boosting (GBM, XGBoost, LightGBM,
  HistGradientBoosting). When to pick each. Feature importance (gain, permutation,
  SHAP) and its traps.
- [ ] Bias-variance in one sentence with a concrete example.
- [ ] Tubi angle: GBM ranking (LambdaMART) is still a strong baseline; when would
  you move off it?

### Day 3 — Clustering, dimensionality, regularization
- [ ] K-Means (spherical, needs K), hierarchical (dendrogram), DBSCAN (density,
  noise), GMM (soft). Choosing K: elbow, silhouette, gap. When clustering is the
  wrong tool.
- [ ] PCA, t-SNE, UMAP: what each is for, what each distorts.
- [ ] Regularization: L1 (sparsity) vs L2 (shrinkage), dropout, early stopping, data
  augmentation.

### Day 4 — Model evaluation (breadth, and a coding-round bridge)
- [ ] Classification: precision, recall, F1, ROC-AUC vs PR-AUC, calibration (Platt,
  isotonic), confusion matrix, threshold choice.
- [ ] Ranking: nDCG, MAP, MRR, Hit@K, Recall@K. Which to use when.
- [ ] Cross-validation, leakage, train/validation/test discipline. This overlaps the
  coding round directly; the vocabulary must be automatic.
- [ ] Imbalance (class weights, focal loss, resampling, threshold), missing data,
  outliers.
- [ ] End of Phase 1 verbal mock (15 min): 3 random topics, 60-sec answer plus one
  follow-up each. Record yourself.

---

## Phase 2 — Breadth: deep learning fundamentals (Days 5 to 7)

The brief names DL fundamentals explicitly. You need to articulate these cleanly
even if your day-to-day is higher level.

### Day 5 — DL basics
- [ ] Backprop in one sentence (chain rule, reverse-mode autodiff). SGD vs momentum
  vs Adam (adaptive per-parameter rates).
- [ ] Vanishing/exploding gradients, batch vs layer norm, weight init (Xavier, He),
  activation choices.
- [ ] When DL beats GBM (unstructured data, huge data, transfer) and when it loses
  (small tabular).

### Day 6 — Attention and transformers
- [ ] Self-attention: softmax(QK^T / sqrt(d)) V. What Q, K, V mean intuitively.
- [ ] Multi-head (different relationship subspaces), positional encoding (sinusoidal,
  learned, RoPE).
- [ ] Encoder-only (BERT), decoder-only (GPT), encoder-decoder (T5). What each suits.

### Day 7 — Embeddings
- [ ] One-hot vs dense embeddings; word2vec (skip-gram, CBOW); contrastive learning
  (in-batch negatives); sentence and document embeddings.
- [ ] Properties: similarity preservation, transfer, dimensionality choice. Serving
  at low latency with ANN (FAISS, ScaNN, HNSW).
- [ ] Tubi angle: title embeddings from co-watch graph vs metadata vs raw content
  (video/audio). Compare three.
- [ ] End of Phase 2 verbal mock (15 min): "explain self-attention to a backend
  engineer," then "how would you embed Tubi's catalog."

---

## Phase 3 — Depth tracks (Days 8 to 17)

Two days per track plus a synthesis day. Build the note bundle, drill the stories,
anticipate follow-ups.

### Days 8 to 9 — Depth: LLM, agents, eval (lead track)
- [ ] Training stack: pretraining (next-token), SFT, RLHF (reward model + PPO), DPO
  (no RL). What each step buys and its failure mode.
- [ ] RAG: retriever + generator, chunking and embedding strategy, when weights are
  not enough, failure modes (retrieval miss, stale index).
- [ ] Hallucinations: causes and mitigations (grounding, citations, constrained
  decoding, lower temperature, verification).
- [ ] Agents: tool use, planning, multi-step reliability, where they break, guardrails.
- [ ] **Eval, your differentiator:** offline vs online eval of LLM systems, LLM-as-judge
  and its biases, rubric design, golden sets, regression suites, human eval, the
  eval-first development loop. Tie to Project Helix instrumentation and your eval work.
- [ ] My story slots: the agentic-analytics system, the Dev CLI, the eval framework.
- [ ] Follow-ups: "how do you know your eval is measuring the right thing," "RLHF vs
  DPO trade-offs," "how do you evaluate an agent that takes actions."

### Days 10 to 11 — Depth: recsys and ranking (domain match)
- [ ] Content-based vs collaborative; user-user and item-item CF; matrix
  factorization (SVD, ALS), implicit feedback. Why MF dominated, why neural won.
- [ ] Two-tower retrieval: user tower, item tower, dot product, in-batch negatives,
  ANN serving. Candidate generation then ranking funnel (retrieve thousands, rank
  hundreds, re-rank, present dozens).
- [ ] Ranking models: wide-and-deep, DeepFM, DCN. Learning to rank: pointwise,
  pairwise (RankNet, LambdaRank), listwise (LambdaMART, ListNet), nDCG surrogates.
- [ ] Sequential/session recsys: GRU4Rec, SASRec, BERT4Rec. Why recent watches beat
  historical averages for streaming.
- [ ] Cold start: new user (content fallback, onboarding, contextual bandits), new
  item (content-embedding fallback, forced exploration, Thompson sampling).
- [ ] Follow-ups: "two-tower vs LambdaMART, when," "nDCG up but watch-time flat, why,"
  "evaluate a recommender without an A/B test."

### Days 12 to 13 — Depth: production ML lifecycle
- [ ] Feature stores: offline/online parity, point-in-time correctness, why it
  matters.
- [ ] Batch vs real-time inference, latency budgets, caching, model servers.
- [ ] Monitoring: feature drift, prediction drift, label drift, concept drift.
  Detection (KS test, PSI). Retraining triggers (calendar, drift, regression).
- [ ] Deployment: shadow, canary, ramped, full, with rollback criteria. Model and
  data versioning, reproducibility.
- [ ] My story slot: a full lifecycle story you can tell in 3 minutes.
- [ ] Follow-ups: "how do you detect drift and what do you do," "ship a new ranking
  model from offline metric to full rollout."

### Days 14 to 15 — Depth: experimentation and causal
- [ ] A/B pitfalls: SRM, peeking, novelty effects, network effects, multiple testing.
- [ ] Interleaving (team-draft) for ranking eval and why it has higher power than A/B.
- [ ] CUPED variance reduction with pre-period covariates.
- [ ] Off-policy evaluation: IPS, doubly robust, when needed (bandits, RL).
- [ ] Uplift modeling: S, T and X learners for heterogeneous treatment effects.
- [ ] Follow-ups: "evaluate a ranking change cheaply," "your A/B is flat but you
  believe the model is better, what next," "how do you evaluate a bandit offline."

### Days 16 to 17 — Advanced breadth and synthesis
- [ ] Bandits (epsilon-greedy, UCB, Thompson), contextual bandits (LinUCB, neural),
  RL framing of recsys and why pure RL is rare in production.
- [ ] Graphs and knowledge graphs, GNN basics at a conceptual level.
- [ ] Grab-bag: No Free Lunch, Lottery Ticket, hyperparameter optimization
  (grid, random, Bayesian, Hyperband), semi/self-supervised, anomaly detection.
- [ ] Synthesis: pick three Tubi surfaces (homepage personalization, up-next
  autoplay, ad CTR) and design the ML for each verbally, 5 min each: data, features,
  model, eval, scale, cold start, A/B plan.

---

## Phase 4 — Verbal mocks (Days 18 to 20)

### Day 18 — Breadth sweep mock (45 min)
- [ ] 8 random questions across Phases 1 and 2. 60 to 90 sec each. Record, listen back,
  mark any you cannot explain cleanly.

### Day 19 — Depth deep-dive mock (45 min)
- [ ] 10-min monologue on the lead depth track, then 20 min of adversarial follow-ups.
  Then a 10-min pivot: "now design our homepage recommender" to drill the recsys bridge.

### Day 20 — Final polish and rest
- [ ] Re-read the four depth note bundles. One-page topic index only, not all notes.
- [ ] Light. No new material.

---

## Question bank (use as self-prompts, add your own)

**LLM / agents / eval (lead depth)**
- How do you evaluate an LLM system, and how do you know the eval is right?
- RLHF vs DPO: what does each do and when do you prefer which?
- Where does RAG help and where does it fail? How do you debug a bad retrieval?
- How do you evaluate an agent that takes actions, not just generates text?
- LLM-as-judge: what biases does it have and how do you control them?

**Recsys / ranking (domain)**
- Design a recommender for Tubi's homepage. Walk the funnel.
- Two-tower vs LambdaMART for ranking: when each?
- Cold start for new titles without hurting metrics?
- nDCG up 2% offline, watch-time flat in A/B. What is going on?
- Evaluate a recommender without an A/B test.

**Production ML**
- Detect model drift, then what?
- Ship a ranking model from offline metric to full rollout.
- Online/offline feature parity: why does it break and how do you prevent it?

**Experimentation / causal**
- Evaluate a ranking change more cheaply than a full A/B.
- A/B is flat but you believe the model is better. Next steps?
- When do you need off-policy evaluation and how does IPS work?

**Classical and DL breadth**
- When does XGBoost beat a neural net, and when does it lose?
- Bias-variance with a concrete example.
- Explain self-attention to a backend engineer.
- ROC-AUC vs PR-AUC: when is each the honest choice?

---

## Tracking notes (1 to 2 lines per day)

- Day 1:
- Day 2:
- ...
