"""
Two-tower retrieval in PyTorch (the framework the Tubi JD names).

Same model as two_tower_numpy.py, now with nn.Embedding towers, autograd and
Adam, trained on CPU on the synthetic interactions. The numpy version shows the
mechanics by hand; this version shows the idiomatic framework code you would
actually ship, so you can speak to both in an interview.

The CoderPad sandbox and some machines do not ship torch, and the first-stage
coding round says deep-learning frameworks may be unavailable. So the numpy
version is the guaranteed-runnable artifact. Run this one locally with:
    uv run --with torch --with numpy --with pandas --with scikit-learn python projects/05_two_tower_dl/two_tower_torch.py
The torch CPU wheel is a large download the first time.
"""

import os
import sys

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # keep the file readable as a reference even without torch
    print("torch is not installed. Install it to run this file:")
    print("  uv run --with torch --with numpy --with pandas --with scikit-learn "
          "python projects/05_two_tower_dl/two_tower_torch.py")
    sys.exit(0)

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "data"))
sys.path.insert(0, os.path.join(HERE, "..", "01_cf_recommender"))
from make_interactions import make_interactions
from cf_recommender import build_matrix, leave_one_out, recommend_mf, recall_at_k

SEED = 42
EMB_DIM = 32
N_EPOCHS = 50
BATCH_SIZE = 256
LEARNING_RATE = 0.01         # Adam, so a smaller step than the hand-rolled SGD
LOGIT_SCALE = 30.0
TOP_K = 10


class TwoTower(nn.Module):
    """A user tower and an item tower, each a lookup embedding table."""

    def __init__(self, n_users, n_titles, dim):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_titles, dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

    def forward(self, user_idx, item_idx):
        return self.user_emb(user_idx), self.item_emb(item_idx)


def train_two_tower(train, dim=EMB_DIM, epochs=N_EPOCHS, batch_size=BATCH_SIZE,
                    lr=LEARNING_RATE, seed=SEED):
    """Train with in-batch-negative softmax cross-entropy and Adam."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_users, n_titles = train.shape
    pairs = np.argwhere(train > 0)

    model = TwoTower(n_users, n_titles, dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        rng.shuffle(pairs)
        epoch_loss, n_batches = 0.0, 0
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            if len(batch) < 2:
                continue
            u = torch.tensor(batch[:, 0], dtype=torch.long)
            i = torch.tensor(batch[:, 1], dtype=torch.long)
            u_vec, i_vec = model(u, i)
            logits = LOGIT_SCALE * (u_vec @ i_vec.T)      # (b, b)
            target = torch.arange(len(batch))             # positive is the diagonal
            loss = loss_fn(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            n_batches += 1
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"  epoch {epoch + 1:3d}  loss {epoch_loss / max(1, n_batches):.4f}")

    return model


def full_scores(model, seen_mask):
    with torch.no_grad():
        scores = (model.user_emb.weight @ model.item_emb.weight.T).numpy()
    scores[seen_mask] = -np.inf
    return scores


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

    print(f"\ntraining torch two-tower ({EMB_DIM}-dim, {N_EPOCHS} epochs):")
    model = train_two_tower(train)

    tt = recall_at_k(full_scores(model, seen_mask), holdout, TOP_K)
    mf = recall_at_k(recommend_mf(train, seen_mask), holdout, TOP_K)
    print(f"\nRecall@{TOP_K} (leave-one-out, {len(holdout)} users):")
    print(f"  matrix_factorization   {mf:.3f}")
    print(f"  two_tower_torch        {tt:.3f}")
    assert tt > 0.3, "torch two-tower should clear a sane floor"
    print("\nall checks passed")


if __name__ == "__main__":
    main()
