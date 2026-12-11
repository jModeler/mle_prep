"""
Synthetic Tubi-flavored user-title interaction data plus a title catalog.

Two tables feed the recommender, ranking and bandit projects:
  - catalog: one row per title, with metadata (genre, content_type, release_year,
    runtime, popularity, is_new_release). Some titles are brand-new with zero
    history, which is the cold-start case.
  - interactions: implicit feedback (user_id, title_id, watched, completed). Watch
    probability follows user taste plus a long-tail title popularity, so a few
    head titles get most of the plays and the tail is sparse.

The data is built so the recommender has real structure to recover:
  - Each user has a latent taste vector over genres.
  - Each title has a latent genre and a popularity draw from a power law.
  - A user watches a title with probability driven by taste-genre match and
    popularity. Completion is a noisier function of the same signal.

Run locally (no system install needed):
    uv run --with numpy --with pandas python projects/data/make_interactions.py

That writes catalog.csv and interactions.csv next to this file and prints a
summary. Import make_interactions() / make_catalog() from the project scripts.
"""

import numpy as np
import pandas as pd

# ---- Generation constants (no magic numbers inline) -------------------------
DEFAULT_N_USERS = 600
DEFAULT_N_TITLES = 400
DEFAULT_SEED = 42

GENRES = ["action", "comedy", "drama", "documentary", "kids", "horror"]
CONTENT_TYPES = ["movie", "series", "live"]
CONTENT_TYPE_PROBS = [0.55, 0.40, 0.05]

RELEASE_YEAR_MIN = 1980
RELEASE_YEAR_MAX = 2026
RUNTIME_MEAN_MIN = 95.0
RUNTIME_STD_MIN = 30.0
RUNTIME_FLOOR_MIN = 20.0
RUNTIME_CEIL_MIN = 240.0

POPULARITY_POWERLAW_EXP = 1.1        # smaller -> heavier head, longer tail
NEW_RELEASE_FRAC = 0.10              # share of titles that are brand-new
COLD_START_TITLE_FRAC = 0.05         # titles held out with ZERO interactions

INTERACTIONS_PER_USER_MEAN = 25      # Poisson mean of plays per user

# Latent-factor model. Each title and each user has a hidden vector. Watch
# probability rises with their dot product, so there is real collaborative
# structure for CF and MF to recover beyond raw popularity. A title's vector sits
# near its genre centroid, so genre metadata still helps the cold-start fallback.
LATENT_DIM = 10
GENRE_CENTROID_SCALE = 1.4           # separation between genre centroids
TITLE_NOISE = 0.5                    # within-genre spread of title vectors
USER_NOISE = 0.5                     # spread of users around their favorite genre
TASTE_SCALE = 1.3                    # how strongly the dot product drives a watch
POPULARITY_LOGIT_WEIGHT = 1.3        # how strongly popularity biases a watch
COMPLETION_BASE = -0.1               # intercept for the completion logit
COMPLETION_TASTE_WEIGHT = 0.12       # the same taste dot product drives completion


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_catalog(n_titles=DEFAULT_N_TITLES, seed=DEFAULT_SEED):
    """Return a title catalog DataFrame with metadata and a latent genre."""
    rng = np.random.default_rng(seed)
    title_ids = np.array([f"t{idx:04d}" for idx in range(n_titles)])
    genre = rng.choice(GENRES, size=n_titles)
    content_type = rng.choice(CONTENT_TYPES, size=n_titles, p=CONTENT_TYPE_PROBS)
    release_year = rng.integers(RELEASE_YEAR_MIN, RELEASE_YEAR_MAX + 1, size=n_titles)
    runtime = np.clip(
        rng.normal(RUNTIME_MEAN_MIN, RUNTIME_STD_MIN, size=n_titles),
        RUNTIME_FLOOR_MIN, RUNTIME_CEIL_MIN,
    )
    # power-law popularity: a few head titles, a long sparse tail
    raw = rng.pareto(POPULARITY_POWERLAW_EXP, size=n_titles) + 1.0
    popularity = raw / raw.sum()
    is_new_release = (rng.random(n_titles) < NEW_RELEASE_FRAC).astype(int)

    return pd.DataFrame({
        "title_id": title_ids,
        "genre": genre,
        "content_type": content_type,
        "release_year": release_year,
        "runtime_min": runtime.round(1),
        "popularity": popularity,
        "is_new_release": is_new_release,
    })


def make_interactions(n_users=DEFAULT_N_USERS, n_titles=DEFAULT_N_TITLES,
                      seed=DEFAULT_SEED):
    """Return (catalog, interactions).

    catalog: see make_catalog.
    interactions: one row per (user, title) play, columns
        user_id, title_id, watched (always 1 here), completed (0/1).
    A slice of titles is held out with ZERO interactions to act as cold-start
    new titles; they still appear in the catalog.
    """
    rng = np.random.default_rng(seed)
    catalog = make_catalog(n_titles, seed)

    # titles reserved as cold-start: no interactions will reference them
    n_cold = max(1, int(n_titles * COLD_START_TITLE_FRAC))
    cold_idx = set(rng.choice(n_titles, size=n_cold, replace=False).tolist())
    warm_mask = np.array([idx not in cold_idx for idx in range(n_titles)])
    warm_titles = np.arange(n_titles)[warm_mask]

    # genre centroids give the latent space its structure; a title sits near its
    # own genre centroid, so genre metadata is a usable proxy for the latent vector
    genre_to_idx = {g: j for j, g in enumerate(GENRES)}
    genre_centroids = rng.normal(0, 1, size=(len(GENRES), LATENT_DIM)) * GENRE_CENTROID_SCALE
    title_genre_idx = np.array([genre_to_idx[g] for g in catalog["genre"]])
    title_factors = (genre_centroids[title_genre_idx]
                     + rng.normal(0, TITLE_NOISE, size=(n_titles, LATENT_DIM)))
    pop_logit = np.log(catalog["popularity"].to_numpy() * n_titles + 1e-9)

    user_ids, title_ids, completed = [], [], []
    for uid in range(n_users):
        # each user has a favorite genre centroid plus noise -> users cluster
        fav = rng.integers(0, len(GENRES))
        user_factor = genre_centroids[fav] + rng.normal(0, USER_NOISE, size=LATENT_DIM)
        n_plays = max(1, rng.poisson(INTERACTIONS_PER_USER_MEAN))

        # watch logit = taste dot product + popularity bias, over warm titles
        dot = title_factors[warm_titles] @ user_factor
        logit = TASTE_SCALE * dot + POPULARITY_LOGIT_WEIGHT * pop_logit[warm_titles]
        probs = np.exp(logit - logit.max())
        probs = probs / probs.sum()
        chosen = rng.choice(warm_titles, size=min(n_plays, len(warm_titles)),
                            replace=False, p=probs)

        for t in chosen:
            match = float(title_factors[t] @ user_factor)
            p_complete = _sigmoid(COMPLETION_BASE + COMPLETION_TASTE_WEIGHT * match)
            user_ids.append(f"u{uid:04d}")
            title_ids.append(catalog["title_id"].iloc[t])
            completed.append(int(rng.random() < p_complete))

    interactions = pd.DataFrame({
        "user_id": user_ids,
        "title_id": title_ids,
        "watched": 1,
        "completed": completed,
    })
    return catalog, interactions


def summarize(catalog, interactions):
    print("catalog shape:", catalog.shape, "| interactions shape:", interactions.shape)
    print("users:", interactions["user_id"].nunique(),
          "| titles with history:", interactions["title_id"].nunique(),
          "| titles in catalog:", catalog["title_id"].nunique())
    cold = set(catalog["title_id"]) - set(interactions["title_id"])
    print("cold-start titles (zero history):", len(cold))
    print("completion rate:", round(interactions["completed"].mean(), 3))
    plays_per_title = interactions["title_id"].value_counts()
    print("plays per title: max", int(plays_per_title.max()),
          "median", int(plays_per_title.median()),
          "-> long tail present:", plays_per_title.max() > 5 * plays_per_title.median())


if __name__ == "__main__":
    import os

    cat, inter = make_interactions()
    here = os.path.dirname(__file__)
    cat.to_csv(os.path.join(here, "catalog.csv"), index=False)
    inter.to_csv(os.path.join(here, "interactions.csv"), index=False)
    print("wrote catalog.csv and interactions.csv")
    summarize(cat, inter)
