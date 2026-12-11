"""
Synthetic Tubi-flavored viewing-session dataset.

One row is one viewing session. The modeling task is to predict `completed`:
whether the user finished the title in that session (watched 90% or more).

The data is built so that practice mirrors the real round:
  - Legitimate signal lives in pre-outcome features (genre, content_type,
    prev_completions, user_tenure_days, is_ad_supported, device, hour_of_day).
  - Two columns are PLANTED LEAKS, measured after the outcome:
        pct_watched   -> the target is literally derived from it
        watch_time_min -> pct_watched * runtime, a slightly noisier leak
    A naive model that keeps these scores near-perfectly. Spotting and dropping
    them is the point of the baseline-critique drill.
  - Messiness is planted on purpose: missing values, outliers, duplicate rows,
    a high-cardinality id, class imbalance (~25% positive).

Run locally (no system install needed):
    uv run --with numpy --with pandas python datasets/make_dataset.py

That writes `sessions.csv` next to this file and prints a summary.
"""

import numpy as np
import pandas as pd

# ---- Generation constants (no magic numbers inline) -------------------------
DEFAULT_N_ROWS = 5000
DEFAULT_N_USERS = 400
DEFAULT_SEED = 42

TARGET_POSITIVE_RATE = 0.25          # ~25% of sessions end completed
COMPLETION_THRESHOLD = 0.90          # completed == pct_watched >= 0.90

DEVICES = ["tv", "mobile", "web", "tablet"]
CONTENT_TYPES = ["movie", "series", "live"]
GENRES = ["action", "comedy", "drama", "documentary", "kids", "horror"]

DEVICE_MISSING_FRAC = 0.08
GENRE_MISSING_FRAC = 0.06
BUFFERING_MISSING_FRAC = 0.10
DUPLICATE_FRAC = 0.03                # fraction of sessions logged twice
OUTLIER_FRAC = 0.01                  # fraction with junk runtime
OUTLIER_RUNTIME = 99999.0            # sentinel junk value

# Latent coefficients that drive the TRUE (pre-outcome) completion signal.
GENRE_EFFECT = {
    "action": 0.3, "comedy": 0.5, "drama": 0.1,
    "documentary": -0.2, "kids": 0.8, "horror": -0.1,
}
CONTENT_EFFECT = {"movie": 0.0, "series": 0.4, "live": -0.5}
AD_EFFECT = -0.3                     # ad-supported sessions complete a bit less
TENURE_COEF = 0.002                  # per day of tenure
PREV_COMPLETION_COEF = 0.15          # per prior completion
HOUR_PRIMETIME_BONUS = 0.2           # 19:00-23:00 completes a bit more


def _logit_intercept_for_rate(scores, target_rate, rng):
    """Find an intercept so that mean sigmoid(score + intercept) ~= target_rate."""
    lo, hi = -10.0, 10.0
    for _ in range(60):                      # bisection on the intercept
        mid = (lo + hi) / 2
        rate = _sigmoid(scores + mid).mean()
        if rate > target_rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_sessions(n_rows=DEFAULT_N_ROWS, n_users=DEFAULT_N_USERS, seed=DEFAULT_SEED):
    """Return a messy sessions DataFrame with a binary `completed` target."""
    rng = np.random.default_rng(seed)

    # --- user-level attributes --------------------------------------------------
    user_ids = np.array([f"u{idx:04d}" for idx in range(n_users)])
    user_tenure = rng.integers(1, 1500, size=n_users)          # days since signup

    # --- session-level draws ----------------------------------------------------
    session_user_idx = rng.integers(0, n_users, size=n_rows)
    device = rng.choice(DEVICES, size=n_rows, p=[0.45, 0.30, 0.15, 0.10])
    content_type = rng.choice(CONTENT_TYPES, size=n_rows, p=[0.5, 0.4, 0.1])
    genre = rng.choice(GENRES, size=n_rows)
    is_ad_supported = rng.integers(0, 2, size=n_rows)
    runtime = np.clip(rng.normal(70, 35, size=n_rows), 5, 240)  # minutes
    buffering = rng.poisson(1.2, size=n_rows).astype(float)

    start = np.datetime64("2026-09-01T00:00:00")
    offsets = rng.integers(0, 60 * 24 * 60, size=n_rows)        # minutes over ~60 days
    timestamp = start + offsets.astype("timedelta64[m]")
    hour_of_day = pd.to_datetime(timestamp).hour

    # prev_completions: a per-user count, correlated with tenure (legit signal)
    prev_completions = rng.poisson(user_tenure[session_user_idx] / 300.0)

    # --- latent true completion score (pre-outcome features only) ---------------
    score = (
        np.array([GENRE_EFFECT[g] for g in genre])
        + np.array([CONTENT_EFFECT[c] for c in content_type])
        + AD_EFFECT * is_ad_supported
        + TENURE_COEF * user_tenure[session_user_idx]
        + PREV_COMPLETION_COEF * prev_completions
        + HOUR_PRIMETIME_BONUS * ((hour_of_day >= 19) & (hour_of_day <= 23))
        + rng.normal(0, 0.5, size=n_rows)
    )
    intercept = _logit_intercept_for_rate(score, TARGET_POSITIVE_RATE, rng)
    p_complete = _sigmoid(score + intercept)
    completed = (rng.random(n_rows) < p_complete).astype(int)

    # --- PLANTED LEAKS: derived from the outcome --------------------------------
    # Completed sessions watched >= threshold; others watched less.
    pct_watched = np.where(
        completed == 1,
        rng.uniform(COMPLETION_THRESHOLD, 1.0, size=n_rows),
        rng.uniform(0.0, COMPLETION_THRESHOLD, size=n_rows),
    )
    watch_time_min = pct_watched * runtime + rng.normal(0, 1.0, size=n_rows)

    df = pd.DataFrame({
        "session_id": np.arange(n_rows),
        "user_id": user_ids[session_user_idx],
        "timestamp": timestamp,
        "device": device,
        "content_type": content_type,
        "genre": genre,
        "hour_of_day": hour_of_day,
        "day_of_week": pd.to_datetime(timestamp).dayofweek,
        "title_runtime_min": runtime,
        "user_tenure_days": user_tenure[session_user_idx],
        "prev_completions": prev_completions,
        "is_ad_supported": is_ad_supported,
        "buffering_events": buffering,
        "watch_time_min": watch_time_min,        # LEAK
        "pct_watched": pct_watched,              # LEAK (target derived from this)
        "completed": completed,                  # TARGET
    })

    # --- inject messiness -------------------------------------------------------
    df = _inject_missing(df, "device", DEVICE_MISSING_FRAC, rng)
    df = _inject_missing(df, "genre", GENRE_MISSING_FRAC, rng)
    df = _inject_missing(df, "buffering_events", BUFFERING_MISSING_FRAC, rng)
    df = _inject_outliers(df, "title_runtime_min", OUTLIER_FRAC, OUTLIER_RUNTIME, rng)
    df = _inject_duplicates(df, DUPLICATE_FRAC, rng)

    return df.reset_index(drop=True)


def _inject_missing(df, col, frac, rng):
    mask = rng.random(len(df)) < frac
    df.loc[mask, col] = np.nan
    return df


def _inject_outliers(df, col, frac, value, rng):
    mask = rng.random(len(df)) < frac
    df.loc[mask, col] = value
    return df


def _inject_duplicates(df, frac, rng):
    n_dup = int(len(df) * frac)
    dup_idx = rng.choice(len(df), size=n_dup, replace=False)
    return pd.concat([df, df.iloc[dup_idx]], ignore_index=True)


def summarize(df):
    print("shape:", df.shape)
    print("\ndtypes:\n", df.dtypes)
    print("\nmissing fraction:\n", df.isna().mean().sort_values(ascending=False).head(6))
    print("\nduplicate rows:", df.duplicated().sum())
    print("\ntarget balance:\n", df["completed"].value_counts(normalize=True))
    print("\nLEAK CHECK: corr of leaky cols with target")
    for col in ["pct_watched", "watch_time_min"]:
        print(f"  {col}: {df[col].corr(df['completed']):.3f}")


if __name__ == "__main__":
    import os

    data = make_sessions()
    out_path = os.path.join(os.path.dirname(__file__), "sessions.csv")
    data.to_csv(out_path, index=False)
    print(f"wrote {out_path}")
    summarize(data)
