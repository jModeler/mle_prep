"""
Completion prediction as a CTR proxy, with probability calibration.

Tubi framing: many product and ad decisions need a probability, not just a rank.
"Nudge the user to finish this title," "show this ad," "autoplay the next episode"
all threshold a predicted probability. A miscalibrated score breaks the decision,
even when the ranking looks fine.

What this builds (on the sessions data from ../../datasets/make_dataset.py):
  - A leakage-safe Pipeline (drop post-outcome leaks, fit preprocessing on train
    only), same discipline as the coding round.
  - PR-AUC and ROC-AUC for an imbalanced target.
  - Probability calibration with CalibratedClassifierCV, measured by Brier score
    and a reliability summary.
  - Threshold selection for a concrete product budget (nudge the top 10% of
    sessions), reported as precision and recall, vs the naive 0.5 cutoff.

Run:
    uv run --with numpy --with pandas --with scikit-learn python projects/04_ctr_completion_calibrated/ctr_calibrated.py
"""

import os
import sys

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    average_precision_score, roc_auc_score, brier_score_loss,
    precision_score, recall_score,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "datasets"))
from make_dataset import make_sessions

SEED = 42
RUNTIME_CLIP_MAX = 240          # clip the junk 99999 outliers
TEST_SIZE = 0.2
NUDGE_BUDGET = 0.10             # we can nudge at most 10% of sessions
CALIBRATION_BINS = 10
LEAKY_COLUMNS = ["pct_watched", "watch_time_min"]   # measured after the outcome
NUMERIC = ["title_runtime_min", "user_tenure_days", "prev_completions",
           "buffering_events", "hour_of_day", "day_of_week", "is_ad_supported"]
CATEGORICAL = ["device", "content_type", "genre"]


def load_clean():
    df = make_sessions().drop_duplicates().reset_index(drop=True)
    df["title_runtime_min"] = df["title_runtime_min"].clip(upper=RUNTIME_CLIP_MAX)
    y = df["completed"]
    X = df[NUMERIC + CATEGORICAL]                      # leaks dropped by selection
    return X, y


def make_pipeline():
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    # class_weight balanced helps recall but inflates probabilities, so this base
    # model is a good calibration candidate.
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    return Pipeline([("pre", pre), ("lr", clf)])


def reliability_gap(y_true, proba):
    """Mean absolute gap between predicted and observed rates across bins."""
    frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=CALIBRATION_BINS,
                                            strategy="quantile")
    return float(np.mean(np.abs(frac_pos - mean_pred)))


def precision_recall_at_budget(y_true, proba, budget):
    """Flag the highest-probability `budget` share of sessions, report P and R."""
    threshold = np.quantile(proba, 1.0 - budget)
    flagged = (proba >= threshold).astype(int)
    return threshold, precision_score(y_true, flagged), recall_score(y_true, flagged)


def main():
    X, y = load_clean()
    print(f"sessions {len(X)} | positive rate {y.mean():.3f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)

    base = make_pipeline().fit(X_train, y_train)
    base_proba = base.predict_proba(X_test)[:, 1]

    # calibrate the base model with isotonic regression on held-out folds
    calibrated = CalibratedClassifierCV(make_pipeline(), method="isotonic", cv=5)
    calibrated.fit(X_train, y_train)
    cal_proba = calibrated.predict_proba(X_test)[:, 1]

    print("\nRanking quality (unchanged by calibration):")
    print(f"  base PR-AUC {average_precision_score(y_test, base_proba):.3f} | "
          f"ROC-AUC {roc_auc_score(y_test, base_proba):.3f}")
    print(f"  cal  PR-AUC {average_precision_score(y_test, cal_proba):.3f} | "
          f"ROC-AUC {roc_auc_score(y_test, cal_proba):.3f}")

    base_brier = brier_score_loss(y_test, base_proba)
    cal_brier = brier_score_loss(y_test, cal_proba)
    print("\nCalibration quality (lower is better):")
    print(f"  base Brier {base_brier:.3f} | reliability gap {reliability_gap(y_test, base_proba):.3f}")
    print(f"  cal  Brier {cal_brier:.3f} | reliability gap {reliability_gap(y_test, cal_proba):.3f}")
    assert cal_brier <= base_brier, "calibration should not worsen the Brier score"

    thr, prec, rec = precision_recall_at_budget(y_test, cal_proba, NUDGE_BUDGET)
    print(f"\nProduct decision: nudge the top {int(NUDGE_BUDGET * 100)}% of sessions")
    print(f"  threshold {thr:.3f} | precision {prec:.3f} | recall {rec:.3f}")
    base_rate = y_test.mean()
    print(f"  precision lift over base rate: {prec / base_rate:.2f}x")
    assert prec > base_rate, "the nudge list should beat random targeting"

    print("\nall checks passed")


if __name__ == "__main__":
    main()
