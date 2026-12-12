# Project 01 — CF recommender with cold start

## Problem and Tubi framing

Recommend titles a user has not watched, from implicit feedback (plays), over a
long-tail catalog. Tubi licenses and retires titles constantly, so brand-new
titles with zero history are a standing case, not a rare one. New users with no
history arrive every day. The recommender needs a warm path and two cold paths.

## ML framing

- Implicit feedback: a play is a positive signal. There are no explicit ratings
  and no reliable negatives, so this is one-class collaborative filtering.
- Warm users and warm titles: collaborative signal (who watched what).
- Cold user: no row in the user-title matrix.
- Cold title: no column in the matrix.

## Approach

`cf_recommender.py` builds a binary user-title matrix and compares three warm
methods under a leave-one-out holdout (hold one watched title per user, rank the
rest, measure Recall@K):

1. **Popularity** baseline: global play counts, same shelf for everyone.
2. **User-user CF**: cosine similarity between user rows, score a title by the
   weighted plays of similar users.
3. **Matrix factorization**: TruncatedSVD latent factors, score = user factor dot
   item factor.

Representative Recall@10: popularity ~0.08, user-user CF ~0.74, MF ~0.72. CF and
MF both beat popularity by a wide margin because the data has latent user and
title structure, not only a popularity head.

### Cold start

- **New user -> popularity fallback.** No history means no collaborative signal,
  so serve the global top-K until the user generates signal. Onboarding genre
  picks sharpen this.
- **New title -> content embeddings.** The script builds title embeddings two
  ways and contrasts them:
  - **Co-watch (item2vec-style):** factorize the title-title co-play matrix. Strong
    for warm titles. A brand-new title has an all-zero co-watch row, so its
    embedding norm is 0. Co-watch is blind to new titles.
  - **Metadata:** one-hot of genre, content_type and a release-year bucket, reduced
    with TruncatedSVD. This needs only the title's own attributes, so it works on
    day one. The script shows a cold comedy title whose nearest metadata neighbors
    are all comedy, then targets the launch to users who watched those neighbors.

## Tradeoffs

- User-user CF is simple and explainable but is O(users squared) at the similarity
  step and does not generalize across users with zero overlap.
- MF generalizes through latent factors and serves fast as a dot product, but the
  factors are harder to explain and need periodic retraining.
- Popularity is a strong, cheap floor. Any model must beat it to earn its place.
- Metadata embeddings are weaker than collaborative signal for warm titles, so use
  them only as the cold-start fallback and switch to collaborative signal once a
  title has plays.

## How this scales and what I would change in production

- Replace the dense matrix with sparse structures, and user-user CF with an
  approximate-nearest-neighbor index (FAISS, ScaNN, HNSW) over item or user
  embeddings.
- Replace TruncatedSVD with implicit ALS (confidence-weighted) or a two-tower
  neural retriever trained with in-batch negatives, then rank the retrieved
  candidates with a separate model (see project 02).
- Replace the metadata proxy with real content embeddings from video, audio and
  subtitles. A multimodal encoder produces a title vector on ingest, so a brand-new
  title lands in the right neighborhood before anyone watches it. The metadata
  embedding here is the stand-in we can run without a GPU.
- Add forced exploration for new titles so they accumulate the plays that
  collaborative methods need (see project 03).
- Serve with a candidate-generation then ranking funnel, cache per-user shelves,
  and refresh on a schedule plus on strong session signals.
- Global scale (100M+ users, the largest catalog in the industry): taste and
  catalog differ by region, so evaluate Recall per region and shard retrieval by
  region where catalogs diverge. A new region launch is a cold-start problem at the
  region level, seeded by metadata recommendations and forced exploration. Monitor
  Recall and the business metric per region and alarm on a drop, not only in
  aggregate.

## Extend it yourself

- Add an implicit ALS with confidence weighting and compare Recall@K to
  TruncatedSVD.
- Add item-item CF and compare to user-user at serving cost.
- Blend collaborative and metadata scores for titles with few plays (a warm-up
  ramp from content to collaborative as plays accumulate).
- Report Recall@K at K in {5, 20, 50} and discuss the retrieval depth tradeoff.

## Run

    uv run --with numpy --with pandas --with scikit-learn python projects/01_cf_recommender/cf_recommender.py
