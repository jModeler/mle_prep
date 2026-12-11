"""
Collaborative filtering recommender with the cold-start edge case.

Tubi framing: recommend titles a user has not watched, from implicit feedback
(plays), over a long-tail catalog that churns constantly. Warm users and warm
titles use collaborative signal. New users and brand-new titles have no history,
so they need a fallback.

What this builds:
  1. Popularity baseline (global top-K minus seen).
  2. User-user CF (cosine similarity on the binary user-title matrix).
  3. Matrix factorization (TruncatedSVD latent factors, score = user . item).
  Evaluated with Recall@K under a leave-one-out holdout.
  4. Cold start:
     - New user -> popularity fallback.
     - New title -> content embeddings (co-watch item2vec-style AND metadata),
       then nearest-neighbor placement. This is the practical stand-in for
       content understanding we cannot do here (raw video needs a GPU).

Run:
    uv run --with numpy --with pandas --with scikit-learn python projects/01_cf_recommender/cf_recommender.py
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import OneHotEncoder, normalize

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from make_interactions import make_interactions

SEED = 42
TOP_K = 10                  # recommend K titles, evaluate Recall@K
MF_FACTORS = 32             # latent dimension for matrix factorization
EMB_FACTORS = 16            # latent dimension for content/co-watch embeddings
YEAR_BUCKET_SIZE = 10       # group release years into decades for metadata
MIN_PLAYS_FOR_HOLDOUT = 2   # a user needs 2+ plays to hold one out


def build_matrix(interactions, users, titles):
    """Return a dense binary user-title matrix (watched = 1)."""
    u_index = {u: i for i, u in enumerate(users)}
    t_index = {t: j for j, t in enumerate(titles)}
    mat = np.zeros((len(users), len(titles)), dtype=np.float32)
    for u, t in zip(interactions["user_id"], interactions["title_id"]):
        mat[u_index[u], t_index[t]] = 1.0
    return mat, u_index, t_index


def leave_one_out(mat, rng):
    """Hold out one watched title per eligible user.

    Returns (train_matrix, holdout) where holdout maps user_row -> held title_col.
    """
    train = mat.copy()
    holdout = {}
    for u in range(mat.shape[0]):
        seen = np.flatnonzero(mat[u])
        if len(seen) >= MIN_PLAYS_FOR_HOLDOUT:
            t = rng.choice(seen)
            train[u, t] = 0.0
            holdout[u] = t
    return train, holdout


def recommend_popularity(train, seen_mask):
    """Score every title by global play count, same scores for all users."""
    pop = train.sum(axis=0)                       # plays per title
    scores = np.tile(pop, (train.shape[0], 1))
    scores[seen_mask] = -np.inf                    # never re-recommend a seen title
    return scores


def recommend_user_user(train, seen_mask):
    """User-user CF: score = sum over users of similarity * their plays."""
    rows = normalize(train, axis=1)               # L2-normalize each user row
    sim = rows @ rows.T                            # cosine similarity matrix
    np.fill_diagonal(sim, 0.0)                     # ignore self
    scores = sim @ train                           # aggregate neighbor plays
    scores[seen_mask] = -np.inf
    return scores


def recommend_mf(train, seen_mask, n_factors=MF_FACTORS):
    """Matrix factorization via TruncatedSVD; score = user factor . item factor."""
    k = min(n_factors, min(train.shape) - 1)
    svd = TruncatedSVD(n_components=k, random_state=SEED)
    user_factors = svd.fit_transform(train)        # (n_users, k)
    item_factors = svd.components_.T               # (n_titles, k)
    scores = user_factors @ item_factors.T
    scores[seen_mask] = -np.inf
    return scores


def recall_at_k(scores, holdout, k=TOP_K):
    """Fraction of held-out titles that land in each user's top-K."""
    hits = 0
    for u, t in holdout.items():
        top = np.argpartition(scores[u], -k)[-k:]
        if t in top:
            hits += 1
    return hits / max(1, len(holdout))


# ---- content embeddings for the cold-start new-title case -------------------

def metadata_embeddings(catalog, titles):
    """Dense title embeddings from metadata (genre, content_type, year bucket).

    This is the fallback that still works for a brand-new title, because it needs
    only the title's own attributes, no interaction history.
    """
    cat = catalog.set_index("title_id").loc[titles].reset_index()
    year_bucket = (cat["release_year"] // YEAR_BUCKET_SIZE).astype(str)
    feats = pd.DataFrame({
        "genre": cat["genre"],
        "content_type": cat["content_type"],
        "year_bucket": year_bucket,
    })
    onehot = OneHotEncoder(handle_unknown="ignore").fit_transform(feats)
    k = min(EMB_FACTORS, min(onehot.shape) - 1)
    emb = TruncatedSVD(n_components=k, random_state=SEED).fit_transform(onehot)
    return normalize(emb)


def cowatch_embeddings(train, n_factors=EMB_FACTORS):
    """item2vec-style embeddings from the co-watch matrix (title-title).

    A brand-new title has no co-watch history, so this method CANNOT embed it.
    That contrast is the point: co-watch is strong for warm titles and silent for
    cold ones, which is why the metadata fallback exists.
    """
    cowatch = train.T @ train                      # titles x titles co-plays
    np.fill_diagonal(cowatch, 0.0)
    k = min(n_factors, min(cowatch.shape) - 1)
    emb = TruncatedSVD(n_components=k, random_state=SEED).fit_transform(cowatch)
    return normalize(emb)


def cold_title_targeting(train, title_emb, target_col, k=TOP_K):
    """Target a brand-new title to users via content-embedding neighbors.

    Find warm titles nearest to the new title in embedding space, then score each
    user by how much they watched those neighbors. Return the top-k user rows.
    """
    sims = title_emb @ title_emb[target_col]
    sims[target_col] = -np.inf
    neighbors = np.argpartition(sims, -k)[-k:]
    user_scores = train[:, neighbors].sum(axis=1)   # affinity to the neighborhood
    return np.argpartition(user_scores, -k)[-k:], neighbors


def main():
    rng = np.random.default_rng(SEED)
    catalog, interactions = make_interactions(seed=SEED)
    users = sorted(interactions["user_id"].unique())
    titles = sorted(catalog["title_id"].unique())   # includes cold-start titles
    mat, u_index, t_index = build_matrix(interactions, users, titles)

    print(f"users {len(users)} | titles {len(titles)} | "
          f"interactions {int(mat.sum())}")

    # --- warm recommendation, Recall@K under leave-one-out -------------------
    train, holdout = leave_one_out(mat, rng)
    seen_mask = train > 0
    methods = {
        "popularity": recommend_popularity(train, seen_mask),
        "user_user_cf": recommend_user_user(train, seen_mask),
        "matrix_factorization": recommend_mf(train, seen_mask),
    }
    print(f"\nRecall@{TOP_K} (leave-one-out, {len(holdout)} users):")
    results = {}
    for name, scores in methods.items():
        r = recall_at_k(scores, holdout, TOP_K)
        results[name] = r
        print(f"  {name:22s} {r:.3f}")
    assert results["user_user_cf"] > results["popularity"], \
        "CF should beat popularity on this structured data"

    # --- cold start: new user -> popularity ----------------------------------
    print("\nNew-user cold start: fall back to global top-", TOP_K)
    pop = mat.sum(axis=0)
    top_pop = [titles[j] for j in np.argpartition(pop, -TOP_K)[-TOP_K:]]
    print("  example popularity shelf:", top_pop[:5], "...")

    # --- cold start: new title -> content embeddings -------------------------
    cold_titles = sorted(set(catalog["title_id"]) - set(interactions["title_id"]))
    meta_emb = metadata_embeddings(catalog, titles)
    cowatch_emb = cowatch_embeddings(train)

    print(f"\nNew-title cold start: {len(cold_titles)} titles have zero history.")
    sample = cold_titles[0]
    col = t_index[sample]
    sims = meta_emb @ meta_emb[col]
    sims[col] = -np.inf
    nn = np.argpartition(sims, -5)[-5:]
    sample_genre = catalog.set_index("title_id").loc[sample, "genre"]
    nn_genres = [catalog.set_index("title_id").loc[titles[j], "genre"] for j in nn]
    print(f"  metadata neighbors of {sample} (genre={sample_genre}): "
          f"genres {nn_genres}")
    print("  co-watch embedding norm for this cold title:",
          round(float(np.linalg.norm(cowatch_emb[col])), 3),
          "(near zero -> co-watch is blind to new titles, metadata is not)")

    target_users, neigh = cold_title_targeting(train, meta_emb, col)
    print(f"  content targeting picks {len(target_users)} users via "
          f"{len(neigh)} neighbor titles for the launch shelf")

    print("\nall checks passed")


if __name__ == "__main__":
    main()
