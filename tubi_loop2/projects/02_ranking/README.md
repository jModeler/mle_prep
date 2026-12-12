# Project 02 — retrieval then ranking

## Problem and Tubi framing

A homepage shelf shows a handful of titles in order. Scoring the whole catalog
with a rich model per request is too slow, so production uses a funnel. Stage one
retrieves a few hundred candidates cheaply. Stage two ranks that small set with a
model that can afford more features. This project is stage two.

## ML framing

- Retrieval (stage one): recall-oriented, cheap, from CF or embeddings (project 01).
- Ranking (stage two): precision-oriented over the retrieved candidates. This is
  learning to rank. The script uses a pointwise GBDT: predict the probability a
  user engages with a candidate, then sort by that probability.
- Evaluation is ranking quality, so the metric is nDCG@K and Recall@K, not
  accuracy. nDCG rewards putting the most relevant titles at the top.

## Approach

`ranking.py`:

1. Splits each user's plays into a PROFILE half and a HOLDOUT half. User features
   come from the profile only, so the labels we predict do not leak into the
   features.
2. Builds a candidate set per user: holdout positives plus sampled negatives
   (titles the user did not watch). This mimics a retrieval stage.
3. Features: user activity (play count, completion rate), a cross feature (the
   user's affinity to the candidate's genre), and title metadata (popularity, year,
   runtime, content_type, genre, is_new_release).
4. Trains a HistGradientBoostingClassifier on train users, evaluates ranking on
   held-out test users.
5. Graded relevance: 2 if completed, 1 if watched, 0 if a negative. nDCG uses the
   graded gains.

Representative result at K=10: popularity ranker nDCG ~0.35, GBDT ranker nDCG
~0.80. The cross feature (genre affinity) carries most of the lift.

## Tradeoffs

- Pointwise is the simplest learning-to-rank setup and trains like a classifier.
  Pairwise (RankNet, LambdaRank) and listwise (LambdaMART) optimize the ordering
  more directly and often raise nDCG, at the cost of a more complex training loop.
- GBDT on tabular features is a strong, fast, explainable ranker. A neural ranker
  (wide and deep, DCN) wins when you add high-cardinality IDs and embeddings.
- Sampled negatives are convenient but biased. Hard-negative mining and logging
  the true candidate set reduce the train and serve gap.

## How this scales and what I would change in production

- Log the real candidate set from the retrieval stage and train on it, so the
  ranker sees the distribution it serves.
- Move to a pairwise or listwise objective once pointwise plateaus.
- Add session and context features (device, time of day, what the user watched in
  this session) and item embeddings from retrieval.
- Watch the offline and online gap. nDCG can rise while watch time stays flat,
  because the label (a past play) is a proxy for the goal (satisfying sessions).
  Confirm with an online test (A/B or interleaving).
- Serve with a latency budget: feature fetch, a fixed candidate count, and a model
  small enough to score that count in a few milliseconds.
- At 100M+ users and a global catalog the ranker runs per request, so cap the
  candidate count and keep the model small. Monitor nDCG and the business metric
  (watch time, completion) per region, and gate every launch on an online test
  because the offline-online gap is the main risk.

## Extend it yourself

- Swap the pointwise target for a pairwise loss and compare nDCG@10.
- Add a session context feature and measure the lift.
- Replace sampled negatives with popularity-sampled negatives and see how the
  metric and the bias change.
- Report nDCG at K in {5, 10, 20} and discuss the shelf-length tradeoff.

## Run

    uv run --with numpy --with pandas --with scikit-learn python projects/02_ranking/ranking.py
