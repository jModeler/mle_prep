# Project 05 — two-tower deep-learning retrieval

The Tubi JD asks for deep learning for recommendation systems in TensorFlow or
PyTorch. Two-tower retrieval is the standard deep model for candidate generation
at streaming scale. This project builds it twice: from scratch in numpy so you can
explain every gradient, and in PyTorch so you can speak to the framework code you
would ship.

## Problem and Tubi framing

The catalog has tens of thousands of titles. Scoring all of them with a rich model
per request is too slow. Retrieval narrows the catalog to a few hundred candidates
in a few milliseconds, then a ranker (project 02) orders that short list. Two-tower
is the retrieval model.

## ML framing

- A user tower maps a user to a vector. An item tower maps a title to a vector.
- The score of a (user, title) pair is the dot product of the two vectors.
- Training pulls a user vector toward the titles the user watched and pushes it
  away from titles the user did not.
- At serving time the item vectors go into an approximate-nearest-neighbor index.
  Retrieval for a user is a nearest-neighbor lookup against the user vector.

## In-batch negatives, and why

Explicit negatives are expensive to pick. In-batch negatives make the other
positives in the same mini-batch serve as negatives for free. For a batch of B
positive pairs, we score every user in the batch against every item in the batch,
a B by B matrix. The correct item for each user is on the diagonal. A softmax
cross-entropy over each row trains the model to rank the true item above its B-1
batch mates.

One known issue: a popular title can appear as another user's positive and act as
a false negative. Production corrects this with a popularity-based logit
adjustment (the logQ correction). The script notes this in the code.

## A detail that matters: the logit scale

Raw dot products of small random vectors are tiny, so the softmax starts almost
flat and the gradient nearly vanishes. The model will not learn. The fix is a
temperature: multiply the logits by a scale (here 30) before the softmax. This is
the single most common reason a from-scratch two-tower fails to train, and a good
thing to be able to explain.

## Results

Representative Recall@10 under the same leave-one-out holdout as project 01:

- popularity ~0.08
- matrix factorization (TruncatedSVD) ~0.72
- two-tower (numpy, in-batch negatives) ~0.52
- two-tower (PyTorch, Adam) ~0.47

The two-tower clears popularity by a wide, statistically significant margin
(paired bootstrap from `../eval_utils.py`). It trails the SVD matrix factorization
here, which is honest and worth saying out loud: on a small dense matrix, SVD is
very strong, and a plain in-batch-negative two-tower without the logQ correction,
hard negatives or side features leaves points on the table. The two-tower wins in
production for different reasons: it ingests user, item and context side features,
it serves retrieval over tens of thousands of items with an ANN index in
milliseconds, and it gives new titles a usable vector from side features on
ingest. Those are the reasons to reach for it, not a higher offline Recall on a toy
matrix.

## How TensorFlow and PyTorch map to this

- `nn.Embedding` is the embedding table. Each tower is one.
- Autograd computes the gradients the numpy file writes by hand.
- The optimizer (Adam here) replaces the manual SGD update.
- TensorFlow Recommenders packages exactly this pattern (a retrieval task with
  in-batch negatives and a factorized top-K metric). The concepts transfer directly.

## How this scales and what I would change in production

- Add side features to each tower: user features (watch history embeddings, device,
  region, tenure) and item features (genre, content embeddings, recency). Side
  features are what let the item tower embed a brand-new title before anyone
  watches it, which solves cold start (project 01).
- Serve retrieval with an ANN index (FAISS, ScaNN, HNSW) over the item vectors.
  Rebuild or incrementally update the index as the catalog churns.
- Add the logQ popularity correction and hard-negative mining.
- 100M+ users and a global catalog: either one model with a region feature, or a
  shared backbone with per-region heads. Regions differ in catalog and taste, so
  evaluate per region, not only in aggregate. A new region launch is a cold-start
  problem at the region level.
- Train on logged candidate sets and serve the same features offline and online to
  avoid a train-serve gap.

## Extend it yourself

- Add the logQ correction (subtract log of the in-batch item frequency from the
  logits) and measure the Recall change.
- Add a title side feature (genre one-hot) to the item tower and see cold-start
  behavior improve.
- Pipe the two-tower's top-200 retrieval into project 02's ranker and measure the
  full funnel nDCG.
- Swap in-batch negatives for sampled negatives from the full catalog and compare.

## Run

The numpy version is the guaranteed-runnable artifact:

    uv run --with numpy --with pandas --with scikit-learn python projects/05_two_tower_dl/two_tower_numpy.py

The PyTorch version needs the torch wheel (a large first-time download):

    uv run --with torch --with numpy --with pandas --with scikit-learn python projects/05_two_tower_dl/two_tower_torch.py
