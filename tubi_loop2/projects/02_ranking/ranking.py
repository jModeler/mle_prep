"""
Retrieval then ranking: a pointwise GBDT ranker over candidate titles.

Tubi framing: a two-stage recommender. Stage one retrieves a few hundred
candidate titles cheaply (CF or embeddings, see project 01). Stage two ranks that
candidate set with a richer model that uses user, title and cross features. This
file is stage two.

What this builds:
  - Per-user leakage-safe split: a PROFILE half builds the user features, a
    HOLDOUT half is the relevance to predict.
  - Candidate set per user: holdout positives plus sampled negatives.
  - Features: user activity and genre affinity, title metadata, and a cross
    feature (user affinity to the candidate's genre).
  - Model: HistGradientBoostingClassifier, pointwise. Ranking score is the
    predicted probability.
  - Evaluation: nDCG@K and Recall@K, graded by completion, against a popularity
    ranker.

Run:
    uv run --with numpy --with pandas --with scikit-learn python projects/02_ranking/ranking.py
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from make_interactions import make_interactions, GENRES

SEED = 42
TOP_K = 10                  # evaluate nDCG@K and Recall@K
PROFILE_FRAC = 0.5          # share of a user's plays used to build features
NEG_PER_USER = 50           # sampled negatives per user in the candidate set
TRAIN_USER_FRAC = 0.7       # users used to train; the rest are the ranking test
MIN_PLAYS = 4               # a user needs this many plays to split profile/holdout

NUMERIC_FEATURES = [
    "user_n_plays", "user_completion_rate", "user_genre_affinity",
    "popularity", "release_year", "runtime_min", "is_new_release",
]
CATEGORICAL_FEATURES = ["genre", "content_type"]


def split_profile_holdout(interactions, rng):
    """Split each eligible user's plays into profile and holdout index lists."""
    profile, holdout = {}, {}
    for uid, grp in interactions.groupby("user_id"):
        idx = grp.index.to_numpy().copy()
        if len(idx) < MIN_PLAYS:
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * PROFILE_FRAC))
        profile[uid] = idx[:cut]
        holdout[uid] = idx[cut:]
    return profile, holdout


def user_features(interactions, profile, catalog):
    """Build per-user features from the PROFILE plays only (no holdout leakage)."""
    genre_of = catalog.set_index("title_id")["genre"]
    feats = {}
    for uid, idx in profile.items():
        rows = interactions.loc[idx]
        genres = genre_of.loc[rows["title_id"]].to_numpy()
        affinity = {g: float(np.mean(genres == g)) for g in GENRES}
        feats[uid] = {
            "user_n_plays": len(idx),
            "user_completion_rate": float(rows["completed"].mean()),
            "genre_affinity_map": affinity,
        }
    return feats


def build_examples(users, holdout, interactions, catalog, u_feats, all_titles, rng):
    """One row per (user, candidate title): features plus a relevance label.

    Relevance: 0 negative, 1 watched not completed, 2 completed.
    """
    watched_by = {uid: set(interactions.loc[idx, "title_id"])
                  for uid, idx in holdout.items()}
    all_watched = interactions.groupby("user_id")["title_id"].agg(set).to_dict()
    completed_by = {
        uid: set(interactions.loc[idx][interactions.loc[idx, "completed"] == 1]["title_id"])
        for uid, idx in holdout.items()
    }
    meta = catalog.set_index("title_id")
    title_pool = np.array(all_titles)

    rows, groups = [], []
    for uid in users:
        if uid not in holdout:
            continue
        positives = watched_by[uid]
        seen = all_watched.get(uid, set())
        neg_pool = title_pool[~np.isin(title_pool, list(seen))]
        negatives = rng.choice(neg_pool, size=min(NEG_PER_USER, len(neg_pool)),
                               replace=False)
        candidates = list(positives) + list(negatives)
        aff = u_feats[uid]["genre_affinity_map"]
        for t in candidates:
            if t in completed_by[uid]:
                rel = 2
            elif t in positives:
                rel = 1
            else:
                rel = 0
            m = meta.loc[t]
            rows.append({
                "user_id": uid,
                "title_id": t,
                "relevance": rel,
                "user_n_plays": u_feats[uid]["user_n_plays"],
                "user_completion_rate": u_feats[uid]["user_completion_rate"],
                "user_genre_affinity": aff[m["genre"]],
                "popularity": m["popularity"],
                "release_year": m["release_year"],
                "runtime_min": m["runtime_min"],
                "is_new_release": m["is_new_release"],
                "genre": m["genre"],
                "content_type": m["content_type"],
            })
            groups.append(uid)
    return pd.DataFrame(rows)


def dcg(gains):
    discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
    return float(np.sum(gains * discounts))


def ndcg_at_k(rels_in_rank_order, k=TOP_K):
    gains = 2.0 ** np.asarray(rels_in_rank_order) - 1.0
    ideal = np.sort(gains)[::-1]
    idcg = dcg(ideal[:k])
    return dcg(gains[:k]) / idcg if idcg > 0 else 0.0


def recall_at_k(rels_in_rank_order, k=TOP_K):
    rels = np.asarray(rels_in_rank_order)
    total_pos = int((rels > 0).sum())
    if total_pos == 0:
        return 0.0
    return float((rels[:k] > 0).sum()) / total_pos


def evaluate(df_test, score_col):
    """Mean nDCG@K and Recall@K over test users, ranking by score_col."""
    ndcgs, recalls = [], []
    for _, grp in df_test.groupby("user_id"):
        order = grp[score_col].to_numpy().argsort()[::-1]
        rels = grp["relevance"].to_numpy()[order]
        ndcgs.append(ndcg_at_k(rels))
        recalls.append(recall_at_k(rels))
    return float(np.mean(ndcgs)), float(np.mean(recalls))


def main():
    rng = np.random.default_rng(SEED)
    catalog, interactions = make_interactions(seed=SEED)
    interactions = interactions.reset_index(drop=True)
    all_titles = sorted(catalog["title_id"].unique())

    profile, holdout = split_profile_holdout(interactions, rng)
    u_feats = user_features(interactions, profile, catalog)
    eligible = sorted(profile.keys())
    rng.shuffle(eligible)
    cut = int(len(eligible) * TRAIN_USER_FRAC)
    train_users, test_users = eligible[:cut], eligible[cut:]
    print(f"eligible users {len(eligible)} | train {len(train_users)} | "
          f"test {len(test_users)}")

    train_df = build_examples(train_users, holdout, interactions, catalog,
                              u_feats, all_titles, rng)
    test_df = build_examples(test_users, holdout, interactions, catalog,
                             u_feats, all_titles, rng)
    print(f"train rows {len(train_df)} | test rows {len(test_df)} | "
          f"train positive rate {round((train_df['relevance'] > 0).mean(), 3)}")

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ("num", "passthrough", NUMERIC_FEATURES),
    ])
    ranker = Pipeline([
        ("pre", pre),
        ("gbdt", HistGradientBoostingClassifier(random_state=SEED)),
    ])
    # pointwise target: watched (relevance > 0) vs sampled negative
    y_train = (train_df["relevance"] > 0).astype(int)
    ranker.fit(train_df, y_train)

    test_df = test_df.copy()
    test_df["model_score"] = ranker.predict_proba(test_df)[:, 1]
    test_df["pop_score"] = test_df["popularity"]

    gbdt_ndcg, gbdt_recall = evaluate(test_df, "model_score")
    pop_ndcg, pop_recall = evaluate(test_df, "pop_score")
    print(f"\nRanking quality at K={TOP_K} (held-out test users):")
    print(f"  popularity ranker   nDCG {pop_ndcg:.3f} | Recall {pop_recall:.3f}")
    print(f"  GBDT ranker         nDCG {gbdt_ndcg:.3f} | Recall {gbdt_recall:.3f}")
    assert gbdt_ndcg > pop_ndcg, "GBDT ranker should beat the popularity ranker"
    print("\nall checks passed")


if __name__ == "__main__":
    main()
