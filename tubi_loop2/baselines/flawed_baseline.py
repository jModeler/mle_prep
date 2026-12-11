"""
Baseline a teammate handed you for the completion-prediction task.

"It gets 97% accuracy, ship it."

Your job (coding-round criterion 6): critique and improve this. Run it, read it,
list every flaw ranked by impact, then rebuild it honestly. Do NOT open
flawed_baseline_ANSWERS.md until you have written your own critique.

Run:
    uv run --with numpy --with pandas --with scikit-learn python baselines/flawed_baseline.py
(It regenerates the dataset in-process, so no CSV is required.)
"""

import sys
import os

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "datasets"))
from make_dataset import make_sessions


def run_baseline():
    df = make_sessions()

    # Use every numeric column as a feature. Easy and fast.
    numeric = df.select_dtypes(include=[np.number]).copy()
    y = numeric.pop("completed")
    X = numeric.drop(columns=["session_id"])

    # Drop rows with any missing value.
    mask = X.notna().all(axis=1)
    X, y = X[mask], y[mask]

    # Scale the features.
    X_scaled = StandardScaler().fit_transform(X)

    # Split and train.
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Accuracy: {acc:.3f}")
    print("Looks great. Shipping.")
    return acc


if __name__ == "__main__":
    run_baseline()
