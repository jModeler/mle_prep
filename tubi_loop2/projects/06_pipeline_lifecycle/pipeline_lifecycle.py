"""
Full-stack ML pipeline lifecycle, end to end.

The Tubi JD asks for building and deploying full ML pipelines: data extraction,
feature development, model training, testing, deployment, then monitoring and
optimizing the deployed model. This script walks every one of those stages on the
sessions data, so you can speak to the whole lifecycle, not only model training.

Stages:
  1. Data extraction      pull a training window
  2. Feature development  drop leaks, pick features, define the transform
  3. Train                fit a leakage-safe Pipeline
  4. Test                 evaluate on a held-out set with the right metric
  5. Package              save a single serving artifact (joblib)
  6. Serve                load it, run batch and single-request inference
  7. Monitor              feature drift (PSI) and a performance check

Run:
    uv run --with numpy --with pandas --with scikit-learn python projects/06_pipeline_lifecycle/pipeline_lifecycle.py
"""

import os
import sys

import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "..", "datasets"))
sys.path.insert(0, os.path.join(HERE, ".."))
from make_dataset import make_sessions
from eval_utils import bootstrap_ci

SEED = 42
PROD_SEED = 7                 # a different draw stands in for a later serving window
TEST_SIZE = 0.2

LEAK_COLUMNS = ["watch_time_min", "pct_watched"]   # measured after the outcome
ID_COLUMNS = ["session_id", "user_id", "timestamp"]
NUMERIC = ["hour_of_day", "day_of_week", "title_runtime_min", "user_tenure_days",
           "prev_completions", "is_ad_supported", "buffering_events"]
CATEGORICAL = ["device", "content_type", "genre"]
TARGET = "completed"

PSI_WARN_THRESHOLD = 0.2      # PSI > 0.2 is a material distribution shift
PSI_BINS = 10
PR_AUC_REGRESSION_TOL = 0.05  # flag if serving PR-AUC drops this far below test
DECISION_THRESHOLD = 0.5
ARTIFACT_PATH = os.path.join(HERE, "model_artifact.joblib")


# ---- 1. data extraction -----------------------------------------------------
def extract_data(seed):
    """Stand-in for pulling a labeled window from the warehouse."""
    return make_sessions(seed=seed)


# ---- 2. feature development -------------------------------------------------
def build_features(df):
    """Drop leaks and ids, return (X, y). Leak handling is a lifecycle concern."""
    X = df[NUMERIC + CATEGORICAL].copy()
    y = df[TARGET].copy()
    return X, y


def build_pipeline():
    """Leakage-safe preprocessing plus a gradient-boosted classifier."""
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    return Pipeline([("pre", pre),
                     ("clf", HistGradientBoostingClassifier(random_state=SEED))])


# ---- 3 and 4. train and test ------------------------------------------------
def train_and_test(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    model = build_pipeline().fit(X_train, y_train)
    test_scores = model.predict_proba(X_test)[:, 1]
    pr_auc = average_precision_score(y_test, test_scores)
    return model, X_test, y_test, test_scores, pr_auc


# ---- 5. package -------------------------------------------------------------
def save_artifact(model, path=ARTIFACT_PATH):
    joblib.dump(model, path)
    return path


def load_artifact(path=ARTIFACT_PATH):
    return joblib.load(path)


# ---- 6. serve ---------------------------------------------------------------
def batch_infer(model, X):
    """Score a batch of rows, return the positive-class probability."""
    return model.predict_proba(X)[:, 1]


def single_infer(model, record):
    """Score one request given as a dict of feature -> value."""
    row = pd.DataFrame([record], columns=NUMERIC + CATEGORICAL)
    return float(model.predict_proba(row)[0, 1])


# ---- 7. monitor -------------------------------------------------------------
def psi(reference, actual, bins=PSI_BINS):
    """Population Stability Index between a reference and an actual sample.

    Bin the reference into quantiles, compare the actual proportions per bin.
    PSI under 0.1 is stable, 0.1 to 0.2 is a minor shift, above 0.2 is material.
    """
    reference = np.asarray(reference, dtype=float)
    actual = np.asarray(actual, dtype=float)
    reference = reference[~np.isnan(reference)]   # a change in NaN rate is its own
    actual = actual[~np.isnan(actual)]            # signal; here we score values only
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_frac = np.histogram(reference, bins=edges)[0] / len(reference)
    act_frac = np.histogram(actual, bins=edges)[0] / len(actual)
    eps = 1e-6
    ref_frac = np.clip(ref_frac, eps, None)
    act_frac = np.clip(act_frac, eps, None)
    return float(np.sum((act_frac - ref_frac) * np.log(act_frac / ref_frac)))


def monitor_features(train_df, prod_df, features):
    """PSI per numeric feature, flag the ones that drifted."""
    report = {}
    for feat in features:
        value = psi(train_df[feat], prod_df[feat])
        report[feat] = (value, value > PSI_WARN_THRESHOLD)
    return report


def main():
    print("stage 1  extract training window")
    train_df = extract_data(SEED)
    print(f"  rows {len(train_df)}  positive rate {train_df[TARGET].mean():.3f}")

    print("stage 2  feature development (drop leaks "
          f"{LEAK_COLUMNS} and ids)")
    X, y = build_features(train_df)
    print(f"  features: {len(NUMERIC)} numeric + {len(CATEGORICAL)} categorical")

    print("stage 3-4  train and test")
    model, X_test, y_test, test_scores, pr_auc = train_and_test(X, y)
    print(f"  held-out PR-AUC {pr_auc:.3f}  (base rate {y.mean():.3f})")

    # a confidence interval on test accuracy at the decision threshold
    preds = (test_scores >= DECISION_THRESHOLD).astype(int)
    correct = (preds == y_test.to_numpy()).astype(int)
    acc, lo, hi = bootstrap_ci(correct)
    print(f"  test accuracy {acc:.3f} 95% CI [{lo:.3f}, {hi:.3f}]")

    print("stage 5  package the serving artifact")
    path = save_artifact(model)
    print(f"  saved {os.path.basename(path)}")

    print("stage 6  serve")
    served = load_artifact(path)
    batch_scores = batch_infer(served, X_test.head(100))
    assert batch_scores.shape == (100,)
    example = X_test.iloc[0].to_dict()
    p = single_infer(served, example)
    print(f"  batch of 100 scored; single-request probability {p:.3f}")
    # the reloaded artifact must match the in-memory model exactly
    assert np.allclose(batch_infer(model, X_test.head(100)), batch_scores)

    print("stage 7  monitor a later serving window")
    prod_df = extract_data(PROD_SEED)
    # simulate a growth campaign: the later window over-represents new users, so
    # user_tenure_days drifts down. This is a realistic covariate shift to catch.
    prod_df = prod_df.assign(
        user_tenure_days=(prod_df["user_tenure_days"] * 0.4).clip(lower=1).astype(int))
    drift = monitor_features(train_df, prod_df, NUMERIC)
    for feat, (value, flagged) in sorted(drift.items(), key=lambda kv: -kv[1][0])[:4]:
        tag = "DRIFT" if flagged else "ok"
        print(f"  PSI {feat:20s} {value:.3f}  {tag}")
    assert drift["user_tenure_days"][1], "the injected tenure shift should flag"

    prod_X, prod_y = build_features(prod_df)
    prod_pr_auc = average_precision_score(prod_y, batch_infer(served, prod_X))
    regressed = prod_pr_auc < pr_auc - PR_AUC_REGRESSION_TOL
    print(f"  serving PR-AUC {prod_pr_auc:.3f} vs test {pr_auc:.3f}  "
          f"{'REGRESSION, retrain' if regressed else 'within tolerance'}")

    print("\nall checks passed")


if __name__ == "__main__":
    main()
