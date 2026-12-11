"""
scikit-learn by example (no AI).

Read, run, then retype each idiom from a blank file until reflexive.
    uv run --with numpy --with pandas --with scikit-learn python fundamentals/sklearn_by_example.py

Sections:
  1. the estimator API (fit, predict, predict_proba)
  2. train_test_split with stratify
  3. classification metrics
  4. a first honest logistic-regression model
  5. Pipeline and ColumnTransformer (leakage-safe preprocessing)
  6. imputation, scaling and one-hot inside the ColumnTransformer
  7. cross-validation with StratifiedKFold
  8. model comparison and the trivial baseline

This is also your first honest end-to-end build. It drops the leaky columns
on purpose; see ../baselines/flawed_baseline_ANSWERS.md for why.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "datasets"))
from make_dataset import make_sessions

SEED = 42
LEAKY_COLUMNS = ["pct_watched", "watch_time_min"]   # measured after the outcome
NUMERIC = ["title_runtime_min", "user_tenure_days", "prev_completions",
           "buffering_events", "hour_of_day", "day_of_week", "is_ad_supported"]
CATEGORICAL = ["device", "content_type", "genre"]


def section(title):
    print(f"\n{'=' * 4} {title} {'=' * 4}")


# 1. the estimator API --------------------------------------------------------
section("1. estimator API")
# Every sklearn model has the same shape: construct, fit(X, y), predict(X).
# Classifiers also have predict_proba(X) for probabilities.
toy_X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
toy_y = np.array([0, 0, 0, 1, 1, 1])
toy = LogisticRegression().fit(toy_X, toy_y)
print("predict:", toy.predict([[1.5], [3.5]]))
print("predict_proba:\n", toy.predict_proba([[1.5], [3.5]]).round(3))

# prepare the real data (dedupe, drop leaks, clip outliers)
df = make_sessions().drop_duplicates().reset_index(drop=True)
df["title_runtime_min"] = df["title_runtime_min"].clip(upper=240)
y = df["completed"]
X = df[NUMERIC + CATEGORICAL]

# 2. train_test_split with stratify ------------------------------------------
section("2. train_test_split")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
print("train/test sizes:", len(X_train), len(X_test))
print("train positive rate:", round(y_train.mean(), 3),
      "| test positive rate:", round(y_test.mean(), 3))

# 3. classification metrics ---------------------------------------------------
section("3. metrics")
# illustrate on toy predictions so the formulas are concrete
y_true = np.array([1, 0, 1, 1, 0, 0, 1, 0])
y_pred = np.array([1, 0, 0, 1, 0, 1, 1, 0])
y_score = np.array([.9, .2, .4, .8, .1, .6, .7, .3])
print("accuracy:", accuracy_score(y_true, y_pred))
print("precision:", round(precision_score(y_true, y_pred), 3),
      "recall:", round(recall_score(y_true, y_pred), 3),
      "f1:", round(f1_score(y_true, y_pred), 3))
print("roc_auc:", round(roc_auc_score(y_true, y_score), 3),
      "pr_auc:", round(average_precision_score(y_true, y_score), 3))
print("confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(y_true, y_pred))

# 4. a first honest logistic-regression model --------------------------------
section("4. honest logistic regression (built in sections 5-6)")

# 5-6. Pipeline + ColumnTransformer -------------------------------------------
section("5-6. Pipeline and ColumnTransformer")
# ColumnTransformer applies different preprocessing to different columns.
# Wrapping it in a Pipeline guarantees transforms fit on TRAIN folds only,
# which is what prevents preprocessing leakage.
preprocess = ColumnTransformer([
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), NUMERIC),
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), CATEGORICAL),
])
logreg = Pipeline([
    ("pre", preprocess),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])
logreg.fit(X_train, y_train)
test_scores = logreg.predict_proba(X_test)[:, 1]
print("held-out ROC-AUC:", round(roc_auc_score(y_test, test_scores), 3))
print("held-out PR-AUC:", round(average_precision_score(y_test, test_scores), 3))
print("classification report:\n", classification_report(y_test, logreg.predict(X_test)))

# 7. cross-validation ---------------------------------------------------------
section("7. cross-validation")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_res = cross_validate(logreg, X, y, cv=cv,
                        scoring=["roc_auc", "average_precision", "accuracy"])
for metric in ["roc_auc", "average_precision", "accuracy"]:
    s = cv_res["test_" + metric]
    print(f"  {metric}: {s.mean():.3f} +/- {s.std():.3f}")

# 8. model comparison and the trivial baseline --------------------------------
section("8. model comparison vs the trivial baseline")
models = {
    "dummy_majority": DummyClassifier(strategy="most_frequent"),
    "logreg": logreg,
    "random_forest": Pipeline([("pre", preprocess),
                               ("clf", RandomForestClassifier(
                                   n_estimators=200, random_state=SEED, class_weight="balanced"))]),
    "hist_gbm": Pipeline([("pre", preprocess),
                          ("clf", HistGradientBoostingClassifier(random_state=SEED))]),
}
print("base positive rate:", round(y.mean(), 3))
for name, model in models.items():
    s = cross_validate(model, X, y, cv=cv, scoring="average_precision")["test_score"]
    print(f"  {name:16s} PR-AUC {s.mean():.3f} +/- {s.std():.3f}")
print("A model only earns its place if it beats the dummy by more than one std.")

print("\nall sections ran.")

# ---------------------------------------------------------------------------
# NOW YOU TRY (no AI, from a blank file, timed)
# ---------------------------------------------------------------------------
# 1. Rebuild the leakage-safe Pipeline (ColumnTransformer + LogisticRegression)
#    from a blank file.  Target 15 min.
# 2. Add a GroupKFold on user_id and compare its PR-AUC to StratifiedKFold.
#    Explain the gap in one sentence (user-generalization vs row-generalization).
# 3. Pick an operating threshold for "auto-play next episode" from the
#    precision-recall tradeoff and justify it in one sentence.
