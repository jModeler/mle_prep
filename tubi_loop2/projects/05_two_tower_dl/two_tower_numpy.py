"""
Two-tower retrieval model from scratch in numpy.

This is the deep-learning recommender the Tubi JD asks for, stripped to its
mechanics so you can deep-dive any component in an interview. A user tower and an
item tower are embedding tables. The score of a (user, title) pair is the dot
product of their vectors. Training uses in-batch negatives and a softmax
cross-entropy loss, with the forward pass, the backward pass and the SGD update
all written by hand.

At serving time the item vectors go into an approximate-nearest-neighbor index,
and retrieval for a user is a nearest-neighbor lookup against the user vector.
That is candidate generation. A separate ranker (project 02) orders the
candidates.

We reuse project 01's data split and baselines so the comparison is fair: the
same leave-one-out holdout, the same popularity and matrix-factorization scorers.

Run:
    uv run --with numpy --with pandas --with scikit-learn python projects/05_two_tower_dl/two_tower_numpy.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "data"))
sys.path.insert(0, os.path.join(HERE, "..", "01_cf_recommender"))
sys.path.insert(0, os.path.join(HERE, ".."))
from make_interactions import make_interactions
from cf_recommender import (
    build_matrix, leave_one_out, recommend_popularity, recommend_mf, recall_at_k,
)
from eval_utils import bootstrap_ci, paired_bootstrap_compare

SEED = 42
EMB_DIM = 32                 # size of each tower's embedding vector
N_EPOCHS = 50                # passes over the positive pairs
BATCH_SIZE = 256             # pairs per batch; batch mates are the negatives
LEARNING_RATE = 0.3          # SGD step size
L2_REG = 1e-5                # weight decay to keep vectors from blowing up
INIT_SCALE = 0.1             # std of the initial random embeddings
LOGIT_SCALE = 30.0           # temperature: raw dot products are tiny, so sharpen
                             # them before softmax or the gradient vanishes
TOP_K = 10                   # recommend K, evaluate Recall@K


def softmax_rows(logits):
    """Row-wise softmax, shifted for numerical stability."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def train_two_tower(train, dim=EMB_DIM, epochs=N_EPOCHS, batch_size=BATCH_SIZE,
                    lr=LEARNING_RATE, reg=L2_REG, seed=SEED, verbose=True):
    """Train user and item embedding tables with in-batch-negative softmax.

    train is the binary user-title matrix after leave-one-out. Returns (U, V),
    the user and item embedding tables.
    """
    rng = np.random.default_rng(seed)
    n_users, n_titles = train.shape
    pairs = np.argwhere(train > 0)                 # (n_pos, 2): [user, title]

    user_emb = rng.normal(0, INIT_SCALE, size=(n_users, dim))
    item_emb = rng.normal(0, INIT_SCALE, size=(n_titles, dim))

    for epoch in range(epochs):
        rng.shuffle(pairs)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            if len(batch) < 2:                     # need at least one negative
                continue
            u_idx = batch[:, 0]
            i_idx = batch[:, 1]
            u_vec = user_emb[u_idx]                 # (b, dim)
            i_vec = item_emb[i_idx]                 # (b, dim)

            # forward: every user scored against every item in the batch.
            # scale sharpens the tiny raw dot products so the softmax is not flat.
            logits = LOGIT_SCALE * (u_vec @ i_vec.T)   # (b, b)
            probs = softmax_rows(logits)
            b = len(batch)
            diag = np.arange(b)
            epoch_loss += -np.log(probs[diag, diag] + 1e-12).mean()
            n_batches += 1

            # backward: cross-entropy grad is (softmax - onehot), averaged, and
            # the scale carries through the chain rule back to the raw dot product
            d_logits = probs.copy()
            d_logits[diag, diag] -= 1.0
            d_logits *= LOGIT_SCALE / b
            d_u = d_logits @ i_vec + reg * u_vec     # (b, dim)
            d_i = d_logits.T @ u_vec + reg * i_vec   # (b, dim)

            # scatter-add handles users or items that repeat inside the batch
            np.add.at(user_emb, u_idx, -lr * d_u)
            np.add.at(item_emb, i_idx, -lr * d_i)

        if verbose and (epoch == 0 or (epoch + 1) % 10 == 0):
            print(f"  epoch {epoch + 1:3d}  loss {epoch_loss / max(1, n_batches):.4f}")

    return user_emb, item_emb


def two_tower_scores(user_emb, item_emb, seen_mask):
    """Full user-by-title score matrix, with seen titles masked out."""
    scores = user_emb @ item_emb.T
    scores[seen_mask] = -np.inf
    return scores


def per_user_hits(scores, holdout, k=TOP_K):
    """Return a 0/1 hit per holdout user, aligned, for the bootstrap tests."""
    hits = []
    for u, t in holdout.items():
        top = np.argpartition(scores[u], -k)[-k:]
        hits.append(1 if t in top else 0)
    return np.array(hits)


def main():
    rng = np.random.default_rng(SEED)
    catalog, interactions = make_interactions(seed=SEED)
    users = sorted(interactions["user_id"].unique())
    titles = sorted(catalog["title_id"].unique())
    mat, _, _ = build_matrix(interactions, users, titles)
    print(f"users {len(users)} | titles {len(titles)} | "
          f"interactions {int(mat.sum())}")

    train, holdout = leave_one_out(mat, rng)
    seen_mask = train > 0

    print(f"\ntraining two-tower ({EMB_DIM}-dim, {N_EPOCHS} epochs, "
          f"in-batch negatives):")
    user_emb, item_emb = train_two_tower(train)

    scores = {
        "popularity": recommend_popularity(train, seen_mask),
        "matrix_factorization": recommend_mf(train, seen_mask),
        "two_tower": two_tower_scores(user_emb, item_emb, seen_mask),
    }

    print(f"\nRecall@{TOP_K} (leave-one-out, {len(holdout)} users):")
    hits = {}
    for name, sc in scores.items():
        hits[name] = per_user_hits(sc, holdout, TOP_K)
        print(f"  {name:22s} {hits[name].mean():.3f}")

    # a confidence interval on the two-tower metric, not just a point estimate
    mean, lo, hi = bootstrap_ci(hits["two_tower"])
    print(f"\ntwo-tower Recall@{TOP_K} 95% CI: {mean:.3f} [{lo:.3f}, {hi:.3f}]")

    # paired test: does two-tower beat popularity, or is the gap noise?
    cmp = paired_bootstrap_compare(hits["two_tower"], hits["popularity"])
    print(f"two-tower minus popularity: gap {cmp['mean_gap']:.3f} "
          f"95% CI [{cmp['ci_low']:.3f}, {cmp['ci_high']:.3f}] "
          f"significant {cmp['significant']}")

    assert hits["two_tower"].mean() > hits["popularity"].mean(), \
        "two-tower should beat popularity on this structured data"
    assert cmp["significant"], "the gap over popularity should be significant"

    print("\nall checks passed")


if __name__ == "__main__":
    main()
