"""
Generator for the daily spaced-repetition quiz notebooks (Days 1 to 10).

It builds, under this folder:
  - day_NN_<slug>.ipynb          one quiz per day (active recall, empty attempt cells)
  - solutions/day_NN_<slug>_solutions.ipynb   the matching reference answers

Design:
  - Active recall first. Each question is a markdown prompt, an empty attempt
    cell, then a self-check cell that prints PASS or FAIL.
  - Checks validate by property or by a baked expected value. They do not show
    the method, so the attempt stays a real test. Selection questions assert the
    exact length AND the exact sorted contents, so a replace-style or wrong-length
    answer cannot pass.
  - Solutions live in a separate notebook per day, never inline in the quiz.
  - Spaced repetition. From Day 2 on, each quiz opens with a recall block pulling
    from earlier days on a 1/3/7-day cadence (Day N reviews N-1, N-3, N-7 where
    those exist), then the new material for the day.

Regenerating resets every attempt cell to blank. That is intended: the user
re-drills from a clean slate.

Run (also self-verifies every check against the reference solution):
  uv run --with nbformat --with numpy --with pandas --with scikit-learn \
      python tubi_loop2/fundamentals/quizzes/make_quizzes.py
"""

import io
import os
import contextlib

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

# ---- constants (no magic numbers inline) ------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTIONS_DIR = os.path.join(HERE, "solutions")
NBFORMAT_VERSION = 4

# ---- preamble builders (composed per day so quizzes are self-contained) -----
BUILD_NUMPY = """
import numpy as np

M = np.arange(12, dtype=float).reshape(3, 4)        # 3 rows, 4 cols, values 0..11
v = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0])   # 1D scores
PTS_A = np.array([[0.0, 0.0], [1.0, 1.0]])          # 2 points in 2D
PTS_B = np.array([[0.0, 1.0], [2.0, 2.0], [0.0, 0.0]])  # 3 points in 2D
rng = np.random.default_rng(42)
""".strip()

BUILD_PANDAS = """
import numpy as np
import pandas as pd

df = pd.DataFrame({
    "device": ["tv", "mobile", "web", "tv", "mobile", "web", "tv", "tablet", np.nan, "tv"],
    "genre": ["comedy", "drama", "comedy", "action", np.nan, "drama", "comedy", "kids", "action", "comedy"],
    "runtime": [90, 45, 120, 30, 60, 90, 90, 22, 200, 90],
    "buffering": [1.0, 0.0, 3.0, np.nan, 2.0, 1.0, 0.0, 5.0, np.nan, 1.0],
    "completed": [1, 0, 1, 0, 0, 1, 1, 0, 0, 1],
})
tier = pd.DataFrame({
    "genre": ["comedy", "drama", "action", "kids"],
    "tier": ["A", "A", "B", "C"],
})
ts_raw = pd.Series(["2026-01-01", "2026-02-15", "2026-03-20"])
dup_df = pd.DataFrame({"a": [1, 1, 2, 3], "b": ["x", "x", "y", "z"]})   # 4 rows, first two identical
""".strip()

BUILD_MODEL = """
import numpy as np
import pandas as pd
from sklearn.model_selection import (train_test_split, StratifiedKFold, KFold,
                                      cross_val_score, cross_validate)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix)

_rng = np.random.default_rng(7)
_N = 200
_device = _rng.choice(["tv", "mobile", "web", "tablet"], size=_N, p=[0.45, 0.30, 0.15, 0.10])
_genre = _rng.choice(["comedy", "drama", "action", "kids"], size=_N)
_runtime = _rng.normal(80, 20, _N).clip(10, 200)
_tenure = _rng.integers(1, 1000, _N).astype(float)
_score = ((_genre == "kids") * 0.8 + (_genre == "comedy") * 0.4
          + (_device == "tv") * 0.3 + 0.002 * _tenure
          + 0.5 * ((_runtime - 80) / 20.0) - 2.8
          + _rng.normal(0, 0.4, _N))
_p = 1.0 / (1.0 + np.exp(-_score))
y = (_rng.random(_N) < _p).astype(int)

mdf = pd.DataFrame({
    "user_id": [f"u{i % 40}" for i in range(_N)],
    "device": _device,
    "genre": _genre,
    "runtime": _runtime,
    "tenure": _tenure,
    "watch_frac": np.where(y == 1, _rng.uniform(0.90, 1.0, _N), _rng.uniform(0.0, 0.90, _N)),
    "completed": y,
})
mdf.loc[_rng.random(_N) < 0.08, "device"] = np.nan
mdf.loc[_rng.random(_N) < 0.06, "runtime"] = np.nan

NUM_COLS = ["runtime", "tenure"]
CAT_COLS = ["device", "genre"]
X = mdf[NUM_COLS + CAT_COLS].copy()
y = mdf["completed"].copy()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

Xn = SimpleImputer(strategy="median").fit_transform(mdf[NUM_COLS])
Xn_tr, Xn_te, yn_tr, yn_te = train_test_split(Xn, y, test_size=0.20, stratify=y, random_state=0)
""".strip()

PIPE_EXTRA = """
pre = ColumnTransformer([
    ("num", Pipeline([("i", SimpleImputer(strategy="median")),
                      ("s", StandardScaler())]), NUM_COLS),
    ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                      ("o", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),
])
pipe = Pipeline([("pre", pre),
                 ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
""".strip()


def q(prompt, stub, solution, check, note):
    """One question: prompt, attempt stub, reference solution, self-check, idiom note."""
    return {"prompt": prompt, "stub": stub, "solution": solution.strip(),
            "check": check.strip(), "note": note}


# =============================================================================
# SPACED-RECALL BANK. Every entry uses a unique `_sr` variable name so several
# can sit in one notebook without clobbering today's answers.
# =============================================================================
SR = {}

SR["np_evens"] = q(
    "Select the even-valued elements of `M` into a 1D array `evens_sr`.",
    "# evens_sr = ...",
    "evens_sr = M[M % 2 == 0]",
    "assert evens_sr.shape == (6,)\n"
    "assert np.array_equal(np.sort(evens_sr), [0, 2, 4, 6, 8, 10])",
    "A boolean mask selects the matching elements, not a replacement.")

SR["np_standardize"] = q(
    "Standardize each column of `M` to mean 0 and std 1. Assign to `Z_sr`.",
    "# Z_sr = ...",
    "Z_sr = (M - M.mean(axis=0)) / M.std(axis=0)",
    "assert Z_sr.shape == M.shape\n"
    "assert np.allclose(Z_sr.mean(axis=0), 0, atol=1e-9)\n"
    "assert np.allclose(Z_sr.std(axis=0), 1, atol=1e-9)",
    "Broadcast a (4,) column stat across the rows.")

SR["np_colmean"] = q(
    "Mean of each column of `M` (length 4). Assign to `cmean_sr`.",
    "# cmean_sr = ...",
    "cmean_sr = M.mean(axis=0)",
    "assert cmean_sr.shape == (4,)\n"
    "assert np.allclose(cmean_sr, [4.0, 5.0, 6.0, 7.0])",
    "axis=0 collapses rows, one value per column.")

SR["np_argsort"] = q(
    "Indices that sort `v` largest to smallest. Assign to `order_sr`.",
    "# order_sr = ...",
    "order_sr = v.argsort()[::-1]",
    "order_sr = np.asarray(order_sr)\n"
    "assert sorted(order_sr.tolist()) == list(range(len(v)))\n"
    "assert np.all(np.diff(v[order_sr]) <= 0)",
    "argsort gives ascending indices, reverse for descending.")

SR["np_where"] = q(
    "Cap `v` from above at 4 (keep if at most 4, else set 4), no loop. Assign to `capped_sr`.",
    "# capped_sr = ...",
    "capped_sr = np.where(v <= 4, v, 4)",
    "assert capped_sr.shape == v.shape\n"
    "assert np.all(capped_sr[v <= 4] == v[v <= 4])\n"
    "assert np.all(capped_sr[v > 4] == 4)",
    "np.where(cond, a, b) selects elementwise.")

SR["np_unique"] = q(
    "Unique values of `v` and their counts. Assign to `vals_sr`, `counts_sr`.",
    "# vals_sr, counts_sr = ...",
    "vals_sr, counts_sr = np.unique(v, return_counts=True)",
    "assert np.array_equal(vals_sr, [1, 2, 3, 4, 5, 9])\n"
    "assert np.array_equal(counts_sr, [2, 1, 1, 1, 1, 1])",
    "np.unique(return_counts=True) is numpy's value_counts.")

SR["pd_filter"] = q(
    "Rows of `df` where device is 'tv' AND completed is 1. Assign to `tvc_sr`.",
    "# tvc_sr = ...",
    "tvc_sr = df[(df['device'] == 'tv') & (df['completed'] == 1)]",
    "assert len(tvc_sr) == 3\n"
    "assert (tvc_sr['device'] == 'tv').all()\n"
    "assert (tvc_sr['completed'] == 1).all()",
    "Combine masks with & and parenthesize each.")

SR["pd_valuecounts"] = q(
    "Counts of each `device` in `df`, missing included. Assign to `dvc_sr`.",
    "# dvc_sr = ...",
    "dvc_sr = df['device'].value_counts(dropna=False)",
    "assert int(dvc_sr.sum()) == 10\n"
    "assert dvc_sr['tv'] == 4 and dvc_sr['mobile'] == 2",
    "dropna=False keeps the NaN bucket, so counts sum to all rows.")

SR["pd_missing"] = q(
    "Fraction missing per column of `df`. Assign to `miss_sr`.",
    "# miss_sr = ...",
    "miss_sr = df.isna().mean()",
    "assert abs(miss_sr['buffering'] - 0.2) < 1e-9\n"
    "assert abs(miss_sr['device'] - 0.1) < 1e-9\n"
    "assert miss_sr['runtime'] == 0",
    "isna().mean() is the per-column missing fraction.")

SR["pd_rate_device"] = q(
    "Completion rate per `device` in `df`, sorted high to low. Assign to `rate_sr`.",
    "# rate_sr = ...",
    "rate_sr = df.groupby('device')['completed'].mean().sort_values(ascending=False)",
    "assert abs(rate_sr['tv'] - 0.75) < 1e-9\n"
    "assert abs(rate_sr['web'] - 1.0) < 1e-9\n"
    "assert rate_sr.iloc[0] == rate_sr.max()",
    "groupby a key, mean the 0/1 target, sort.")

SR["pd_named"] = q(
    "Grouped by `device`, a frame with `n` (row count) and `avg_runtime`. Named aggregation. Assign to `named_sr`.",
    "# named_sr = ...",
    "named_sr = df.groupby('device').agg(n=('completed', 'size'), avg_runtime=('runtime', 'mean'))",
    "assert list(named_sr.columns) == ['n', 'avg_runtime']\n"
    "assert named_sr.loc['tv', 'n'] == 4\n"
    "assert abs(named_sr.loc['tv', 'avg_runtime'] - 75.0) < 1e-9",
    "Named aggregation: new_col=(source_col, func).")

SR["pd_map"] = q(
    "Copy of `df` with `dev_code` mapping tv->T, mobile->M, web->W, tablet->B. Assign to `dfcode_sr`. Leave `df` unchanged.",
    "# dfcode_sr = ...",
    "dfcode_sr = df.assign(dev_code=df['device'].map({'tv':'T','mobile':'M','web':'W','tablet':'B'}))",
    "assert dfcode_sr.loc[0, 'dev_code'] == 'T'\n"
    "assert 'dev_code' not in df.columns",
    "assign returns a copy, map recodes values.")

SR["pd_merge"] = q(
    "`df` left-joined with `tier` on `genre`. Assign to `merged_sr`.",
    "# merged_sr = ...",
    "merged_sr = df.merge(tier, on='genre', how='left')",
    "assert len(merged_sr) == 10\n"
    "assert merged_sr.loc[0, 'tier'] == 'A'\n"
    "assert merged_sr.loc[3, 'tier'] == 'B'",
    "A left merge keeps all left rows.")

SR["pd_clean"] = q(
    "Copy of `df` with `buffering` median-filled and `runtime` clipped to max 150. Assign to `clean_sr`.",
    "# clean_sr = ...",
    "clean_sr = df.assign(buffering=df['buffering'].fillna(df['buffering'].median()), runtime=df['runtime'].clip(upper=150))",
    "assert clean_sr['buffering'].isna().sum() == 0\n"
    "assert clean_sr.loc[8, 'runtime'] == 150\n"
    "assert clean_sr.loc[3, 'buffering'] == 1.0",
    "fillna imputes, clip(upper=...) caps outliers.")

SR["sk_fit_proba"] = q(
    "Fit a LogisticRegression on (`Xn_tr`, `yn_tr`), class-1 probabilities on `Xn_te`. Assign to `proba_sr`.",
    "# proba_sr = ...",
    "from sklearn.linear_model import LogisticRegression as _LR\n"
    "proba_sr = _LR(max_iter=1000).fit(Xn_tr, yn_tr).predict_proba(Xn_te)[:, 1]",
    "proba_sr = np.asarray(proba_sr)\n"
    "assert proba_sr.shape == yn_te.shape\n"
    "assert proba_sr.min() >= 0 and proba_sr.max() <= 1",
    "predict_proba returns a column per class, take index 1.")

SR["sk_accuracy"] = q(
    "Fit a LogisticRegression on (`Xn_tr`, `yn_tr`), accuracy on `Xn_te`. Assign to `acc_sr`.",
    "# acc_sr = ...",
    "from sklearn.linear_model import LogisticRegression as _LR\n"
    "from sklearn.metrics import accuracy_score as _acc\n"
    "acc_sr = _acc(yn_te, _LR(max_iter=1000).fit(Xn_tr, yn_tr).predict(Xn_te))",
    "assert 0.0 <= acc_sr <= 1.0",
    "accuracy_score(y_true, y_pred).")

SR["eda_balance"] = q(
    "Normalized class balance of `mdf['completed']`. Assign to `balance_sr`.",
    "# balance_sr = ...",
    "balance_sr = mdf['completed'].value_counts(normalize=True)",
    "assert abs(balance_sr.sum() - 1.0) < 1e-9\n"
    "assert len(balance_sr) == 2\n"
    "assert balance_sr.min() < 0.5",
    "value_counts(normalize=True) gives class shares.")

SR["eda_leaks"] = q(
    "A list of `mdf` columns that cannot be features (post-outcome or an id). Include the post-outcome one. Assign to `leaks_sr`.",
    "# leaks_sr = ...",
    "leaks_sr = ['watch_frac', 'user_id']",
    "assert isinstance(leaks_sr, list)\n"
    "assert 'watch_frac' in leaks_sr",
    "watch_frac is set from the label, so it cannot exist at prediction time.")

SR["pipe_pre"] = q(
    "ColumnTransformer `pre_sr`: median-impute + scale `NUM_COLS`, most-frequent-impute + one-hot (handle_unknown='ignore') `CAT_COLS`.",
    "# pre_sr = ...",
    "pre_sr = ColumnTransformer([\n"
    "    ('num', Pipeline([('i', SimpleImputer(strategy='median')), ('s', StandardScaler())]), NUM_COLS),\n"
    "    ('cat', Pipeline([('i', SimpleImputer(strategy='most_frequent')), ('o', OneHotEncoder(handle_unknown='ignore'))]), CAT_COLS),\n"
    "])",
    "from sklearn.compose import ColumnTransformer as _CT\n"
    "assert isinstance(pre_sr, _CT)\n"
    "_o = pre_sr.fit(Xtr).transform(Xte)\n"
    "_a = _o.toarray() if hasattr(_o, 'toarray') else _o\n"
    "assert _a.shape[0] == len(Xte) and _a.shape[1] > len(NUM_COLS)\n"
    "assert np.isnan(_a).sum() == 0",
    "ColumnTransformer routes each column group to its own steps.")

SR["pipe_pipe"] = q(
    "A Pipeline of a leakage-safe ColumnTransformer then LogisticRegression(class_weight='balanced'), fit on (`Xtr`,`ytr`). Assign to `pipe_sr`.",
    "# pipe_sr = ...",
    "_p = ColumnTransformer([\n"
    "    ('num', Pipeline([('i', SimpleImputer(strategy='median')), ('s', StandardScaler())]), NUM_COLS),\n"
    "    ('cat', Pipeline([('i', SimpleImputer(strategy='most_frequent')), ('o', OneHotEncoder(handle_unknown='ignore'))]), CAT_COLS),\n"
    "])\n"
    "pipe_sr = Pipeline([('pre', _p), ('clf', LogisticRegression(max_iter=1000, class_weight='balanced'))]).fit(Xtr, ytr)",
    "from sklearn.pipeline import Pipeline as _P\n"
    "from sklearn.compose import ColumnTransformer as _CT\n"
    "assert isinstance(pipe_sr, _P)\n"
    "assert any(isinstance(s, _CT) for s in pipe_sr.named_steps.values())\n"
    "assert pipe_sr.predict(Xte).shape == yte.shape",
    "A Pipeline chains preprocessing and the model as one estimator.")


# =============================================================================
# QUESTION BANK, keyed by day. Each day lists spaced-recall then today.
# =============================================================================
DAYS = [
    # ---------------------------------------------------------------- Day 1 --
    dict(num=1, slug="numpy_i", title="NumPy I: arrays, indexing, broadcasting",
         topic="arrays and dtypes, reshape, boolean-mask selection, fancy indexing, axis 0 vs 1, broadcasting",
         builders=[BUILD_NUMPY], extra="", spaced=[], today=[
            q("From `M` make `flat` (1D length 12) and `M2` (reshaped to (4,3)).",
              "# flat = ...\n# M2 = ...",
              "flat = M.reshape(-1)\nM2 = M.reshape(4, 3)",
              "assert flat.ndim == 1 and flat.size == 12\n"
              "assert np.array_equal(flat, list(range(12)))\n"
              "assert M2.shape == (4, 3)\n"
              "assert np.array_equal(M2, [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])",
              "reshape(-1) flattens, reshape(r, c) relays out (a transpose would reorder)."),
            q("SELECT the even-valued elements of `M` into a 1D array `evens`.",
              "# evens = ...",
              "evens = M[M % 2 == 0]",
              "assert evens.shape == (6,)\n"
              "assert np.array_equal(np.sort(evens), [0, 2, 4, 6, 8, 10])",
              "A boolean mask returns only the matching elements, it does not replace."),
            q("SELECT the odd-valued elements of `M` into a 1D array `odds`.",
              "# odds = ...",
              "odds = M[M % 2 == 1]",
              "assert odds.shape == (6,)\n"
              "assert np.array_equal(np.sort(odds), [1, 3, 5, 7, 9, 11])",
              "Same mask idea with the odd condition."),
            q("SELECT the elements of `M` greater than 5 into a 1D array `big`.",
              "# big = ...",
              "big = M[M > 5]",
              "assert big.shape == (6,)\n"
              "assert np.array_equal(np.sort(big), [6, 7, 8, 9, 10, 11])",
              "A threshold mask selects, the length is only the matching count."),
            q("SELECT the elements of `M` with a COMPOUND mask, greater than 2 AND less than 9, into `mids`.",
              "# mids = ...",
              "mids = M[(M > 2) & (M < 9)]",
              "assert mids.shape == (6,)\n"
              "assert np.array_equal(np.sort(mids), [3, 4, 5, 6, 7, 8])",
              "Combine masks with &, parenthesize each side."),
            q("COUNT how many elements of `M` are greater than 5. Assign the integer to `n_big`.",
              "# n_big = ...",
              "n_big = int((M > 5).sum())",
              "assert isinstance(n_big, int)\n"
              "assert n_big == 6",
              "Summing a boolean mask counts the True values."),
            q("Replace (do not select): make `M3`, a copy of `M` with every element greater than 6 set to -1.",
              "# M3 = ...",
              "M3 = M.copy()\nM3[M3 > 6] = -1",
              "assert M3.shape == M.shape\n"
              "assert np.all(M3[M > 6] == -1)\n"
              "assert np.array_equal(M3[M <= 6], M[M <= 6])",
              "Assigning through a mask replaces in place, so copy first. This is the opposite of selecting."),
            q("Make `col_means`: the mean of each column of `M` (length 4).",
              "# col_means = ...",
              "col_means = M.mean(axis=0)",
              "assert col_means.shape == (4,)\n"
              "assert np.allclose(col_means, [4.0, 5.0, 6.0, 7.0])",
              "axis=0 collapses rows."),
            q("Make `row_sums`: the sum of each row of `M` (length 3).",
              "# row_sums = ...",
              "row_sums = M.sum(axis=1)",
              "assert row_sums.shape == (3,)\n"
              "assert np.array_equal(row_sums, [6, 22, 38])",
              "axis=1 collapses columns, one value per row."),
            q("Make `Z`: `M` standardized per column (each column mean 0, std 1) via broadcasting.",
              "# Z = ...",
              "Z = (M - M.mean(axis=0)) / M.std(axis=0)",
              "assert Z.shape == M.shape\n"
              "assert np.allclose(Z.mean(axis=0), 0, atol=1e-9)\n"
              "assert np.allclose(Z.std(axis=0), 1, atol=1e-9)",
              "A (4,) stat broadcasts across the 3 rows."),
            q("Make `picked`: rows 0 and 2 of `M`, in that order (shape (2,4)).",
              "# picked = ...",
              "picked = M[[0, 2]]",
              "assert picked.shape == (2, 4)\n"
              "assert np.array_equal(picked, [[0, 1, 2, 3], [8, 9, 10, 11]])",
              "Fancy indexing with a list of row positions."),
            q("Make `third_col`: the third column (index 2) of `M` as a 1D array.",
              "# third_col = ...",
              "third_col = M[:, 2]",
              "assert third_col.shape == (3,)\n"
              "assert np.array_equal(third_col, [2, 6, 10])",
              "Slice all rows, one column, with M[:, j]."),
         ]),
    # ---------------------------------------------------------------- Day 2 --
    dict(num=2, slug="numpy_ii", title="NumPy II: reductions, vectorization",
         topic="reductions, argmax and argsort, np.where, np.unique, cumsum, pairwise distances",
         builders=[BUILD_NUMPY], extra="",
         spaced=[SR["np_evens"], SR["np_standardize"], SR["np_colmean"]],
         today=[
            q("Make `total`, `avg`, `biggest`: the sum, mean and max of `v`.",
              "# total, avg, biggest = ...",
              "total, avg, biggest = v.sum(), v.mean(), v.max()",
              "assert abs(total - 25.0) < 1e-9\n"
              "assert abs(avg - 25.0 / 7) < 1e-9\n"
              "assert abs(biggest - 9.0) < 1e-9",
              "sum/mean/max are array methods."),
            q("Make `smallest`, `idx_min`: the minimum of `v` and the index of its first occurrence.",
              "# smallest, idx_min = ...",
              "smallest, idx_min = v.min(), v.argmin()",
              "assert abs(smallest - 1.0) < 1e-9\n"
              "assert idx_min == 1",
              "argmin returns the first position of the minimum."),
            q("Make `idx_max` (index of the max of `v`) and `order_desc` (indices sorting `v` largest to smallest).",
              "# idx_max = ...\n# order_desc = ...",
              "idx_max = v.argmax()\norder_desc = v.argsort()[::-1]",
              "assert idx_max == 5\n"
              "order_desc = np.asarray(order_desc)\n"
              "assert sorted(order_desc.tolist()) == list(range(len(v)))\n"
              "assert np.all(np.diff(v[order_desc]) <= 0)",
              "argmax for the position, argsort[::-1] for a descending order."),
            q("Make `order_asc`: indices sorting `v` smallest to largest.",
              "# order_asc = ...",
              "order_asc = v.argsort()",
              "order_asc = np.asarray(order_asc)\n"
              "assert sorted(order_asc.tolist()) == list(range(len(v)))\n"
              "assert np.all(np.diff(v[order_asc]) >= 0)",
              "argsort returns ascending order indices."),
            q("Make `capped`: `v` kept where at most 4, else replaced with 4. No loop.",
              "# capped = ...",
              "capped = np.where(v <= 4, v, 4)",
              "assert capped.shape == v.shape\n"
              "assert np.all(capped[v <= 4] == v[v <= 4])\n"
              "assert np.all(capped[v > 4] == 4)",
              "np.where(cond, a, b) selects elementwise."),
            q("Make `floored`: `v` with every value below 2 set to 0, the rest unchanged. No loop.",
              "# floored = ...",
              "floored = np.where(v < 2, 0, v)",
              "assert floored.shape == v.shape\n"
              "assert np.all(floored[v < 2] == 0)\n"
              "assert np.all(floored[v >= 2] == v[v >= 2])",
              "np.where again, with the threshold flipped."),
            q("Make `vals`, `counts`: the unique values of `v` and how often each occurs.",
              "# vals, counts = ...",
              "vals, counts = np.unique(v, return_counts=True)",
              "assert np.array_equal(vals, [1, 2, 3, 4, 5, 9])\n"
              "assert np.array_equal(counts, [2, 1, 1, 1, 1, 1])",
              "np.unique(return_counts=True) is numpy's value_counts."),
            q("Make `cs`: the cumulative sum of `v`.",
              "# cs = ...",
              "cs = np.cumsum(v)",
              "assert cs.shape == v.shape\n"
              "assert abs(cs[0] - 3.0) < 1e-9 and abs(cs[-1] - 25.0) < 1e-9\n"
              "assert np.all(np.diff(cs) >= 0)",
              "cumsum is a running total, last entry equals the sum."),
            q("Make `D`: the (2,3) Euclidean distance matrix between `PTS_A` and `PTS_B`, no loop.",
              "# D = ...",
              "D = np.sqrt(((PTS_A[:, None, :] - PTS_B[None, :, :]) ** 2).sum(axis=2))",
              "assert D.shape == (2, 3)\n"
              "assert np.allclose(D, [[1.0, np.sqrt(8), 0.0], [1.0, np.sqrt(2), np.sqrt(2)]])",
              "Insert new axes so the subtraction broadcasts to (2,3,2)."),
            q("Make `nn`: for each point in `PTS_A`, the index into `PTS_B` of its nearest point.",
              "# nn = ...",
              "nn = np.sqrt(((PTS_A[:, None, :] - PTS_B[None, :, :]) ** 2).sum(axis=2)).argmin(axis=1)",
              "nn = np.asarray(nn)\n"
              "assert nn.shape == (2,)\n"
              "assert np.array_equal(nn, [2, 0])",
              "argmin(axis=1) picks the closest column per row."),
            q("Make `draws`: 5 random floats in [0, 1) drawn from the seeded `rng`.",
              "# draws = ...",
              "draws = rng.random(5)",
              "draws = np.asarray(draws)\n"
              "assert draws.shape == (5,)\n"
              "assert draws.min() >= 0 and draws.max() < 1",
              "rng = np.random.default_rng(seed) gives reproducible draws."),
         ]),
    # ---------------------------------------------------------------- Day 3 --
    dict(num=3, slug="pandas_i", title="Pandas I: load, inspect, select, filter",
         topic="inspect, dtypes, missing data, column and row selection, boolean filtering, isin",
         builders=[BUILD_NUMPY, BUILD_PANDAS], extra="",
         spaced=[SR["np_argsort"], SR["np_where"], SR["np_standardize"]],
         today=[
            q("Make `n_rows`, `n_cols`: the row and column counts of `df`.",
              "# n_rows, n_cols = ...",
              "n_rows, n_cols = df.shape",
              "assert n_rows == 10 and n_cols == 5",
              "df.shape is (rows, cols)."),
            q("Make `first3`: the first 3 rows of `df`.",
              "# first3 = ...",
              "first3 = df.head(3)",
              "assert first3.shape == (3, 5)\n"
              "assert list(first3['device']) == ['tv', 'mobile', 'web']",
              "head(n) returns the top n rows."),
            q("Make `n_num`: how many columns of `df` are numeric.",
              "# n_num = ...",
              "n_num = df.select_dtypes(include='number').shape[1]",
              "assert int(n_num) == 3",
              "runtime, buffering and completed are the numeric columns."),
            q("Make `miss`: the fraction missing per column of `df`.",
              "# miss = ...",
              "miss = df.isna().mean()",
              "assert abs(miss['buffering'] - 0.2) < 1e-9\n"
              "assert abs(miss['device'] - 0.1) < 1e-9\n"
              "assert miss['runtime'] == 0",
              "isna().mean() averages the boolean missing mask."),
            q("Make `dev_counts`: counts of each `device`, missing as its own entry.",
              "# dev_counts = ...",
              "dev_counts = df['device'].value_counts(dropna=False)",
              "assert int(dev_counts.sum()) == 10\n"
              "assert dev_counts['tv'] == 4 and dev_counts['mobile'] == 2",
              "dropna=False keeps the NaN bucket."),
            q("Make `sub`: just the `device` and `completed` columns of `df`.",
              "# sub = ...",
              "sub = df[['device', 'completed']]",
              "assert sub.shape == (10, 2)\n"
              "assert list(sub.columns) == ['device', 'completed']",
              "Pass a list of names to select several columns."),
            q("Make `g7`: the `genre` value at row label 7.",
              "# g7 = ...",
              "g7 = df.loc[7, 'genre']",
              "assert g7 == 'kids'",
              ".loc[row_label, col] selects a single labeled cell."),
            q("SELECT rows of `df` where device is 'tv' AND completed is 1. Assign to `tv_completed`.",
              "# tv_completed = ...",
              "tv_completed = df[(df['device'] == 'tv') & (df['completed'] == 1)]",
              "assert len(tv_completed) == 3\n"
              "assert (tv_completed['device'] == 'tv').all()\n"
              "assert (tv_completed['completed'] == 1).all()",
              "Compound mask with & and parentheses."),
            q("SELECT rows of `df` where runtime is between 45 and 120 inclusive. Assign to `mid`.",
              "# mid = ...",
              "mid = df[df['runtime'].between(45, 120)]",
              "assert len(mid) == 7\n"
              "assert mid['runtime'].between(45, 120).all()",
              "Series.between(a, b) is inclusive on both ends."),
            q("SELECT rows of `df` where runtime is greater than 90. Assign to `long`.",
              "# long = ...",
              "long = df[df['runtime'] > 90]",
              "assert len(long) == 2\n"
              "assert (long['runtime'] > 90).all()",
              "A strict threshold mask, so 90 itself is excluded."),
            q("SELECT rows of `df` where genre is 'drama' or 'kids' using isin. Assign to `dk`.",
              "# dk = ...",
              "dk = df[df['genre'].isin(['drama', 'kids'])]",
              "assert len(dk) == 3\n"
              "assert dk['genre'].isin(['drama', 'kids']).all()",
              "isin tests membership against a set of values."),
            q("SELECT rows of `df` where device is not missing. Assign to `have_dev`.",
              "# have_dev = ...",
              "have_dev = df[df['device'].notna()]",
              "assert len(have_dev) == 9\n"
              "assert have_dev['device'].notna().all()",
              "notna() is the mask for present values."),
         ]),
    # ---------------------------------------------------------------- Day 4 --
    dict(num=4, slug="pandas_ii", title="Pandas II: groupby and aggregation",
         topic="groupby, agg, named aggregation, size, sum, max, transform, multi-key groupby",
         builders=[BUILD_NUMPY, BUILD_PANDAS], extra="",
         spaced=[SR["pd_filter"], SR["pd_valuecounts"], SR["np_standardize"], SR["np_evens"]],
         today=[
            q("Make `rate_by_device`: completion rate per `device`, sorted high to low.",
              "# rate_by_device = ...",
              "rate_by_device = df.groupby('device')['completed'].mean().sort_values(ascending=False)",
              "assert abs(rate_by_device['tv'] - 0.75) < 1e-9\n"
              "assert abs(rate_by_device['web'] - 1.0) < 1e-9\n"
              "assert rate_by_device.iloc[0] == rate_by_device.max()",
              "groupby a key, mean the target, sort."),
            q("Make `rate_by_genre`: completion rate per `genre`.",
              "# rate_by_genre = ...",
              "rate_by_genre = df.groupby('genre')['completed'].mean()",
              "assert abs(rate_by_genre['comedy'] - 1.0) < 1e-9\n"
              "assert abs(rate_by_genre['drama'] - 0.5) < 1e-9",
              "Same groupby-mean pattern on a different key."),
            q("Make `n_by_genre`: the number of rows per `genre`.",
              "# n_by_genre = ...",
              "n_by_genre = df.groupby('genre').size()",
              "assert int(n_by_genre.sum()) == 9\n"
              "assert n_by_genre['comedy'] == 4 and n_by_genre['drama'] == 2",
              "groupby().size() counts rows per group, NaN keys dropped."),
            q("Make `comp_by_genre`: the total number of completions per `genre`.",
              "# comp_by_genre = ...",
              "comp_by_genre = df.groupby('genre')['completed'].sum()",
              "assert comp_by_genre['comedy'] == 4\n"
              "assert comp_by_genre['drama'] == 1",
              "Summing a 0/1 column counts the positives per group."),
            q("Make `summary`: grouped by `device`, columns `n` (row count) and `avg_runtime`. Named aggregation.",
              "# summary = ...",
              "summary = df.groupby('device').agg(n=('completed', 'size'), avg_runtime=('runtime', 'mean'))",
              "assert list(summary.columns) == ['n', 'avg_runtime']\n"
              "assert summary.loc['tv', 'n'] == 4\n"
              "assert abs(summary.loc['tv', 'avg_runtime'] - 75.0) < 1e-9",
              "Named aggregation: new_col=(source_col, func)."),
            q("Make `rt`: grouped by `genre`, the mean, median and count of runtime.",
              "# rt = ...",
              "rt = df.groupby('genre')['runtime'].agg(['mean', 'median', 'count'])",
              "assert set(['mean', 'median', 'count']).issubset(rt.columns)\n"
              "assert rt.loc['comedy', 'count'] == 4\n"
              "assert abs(rt.loc['comedy', 'mean'] - 97.5) < 1e-9",
              "Pass a list of funcs to agg for several stats at once."),
            q("Make `maxrt`: the maximum runtime per `device`.",
              "# maxrt = ...",
              "maxrt = df.groupby('device')['runtime'].max()",
              "assert maxrt['tv'] == 90 and maxrt['web'] == 120",
              "max is just another aggregation."),
            q("Make `two`: completion rate grouped by `device` and `genre` together.",
              "# two = ...",
              "two = df.groupby(['device', 'genre'])['completed'].mean()",
              "import pandas as _pd\n"
              "assert isinstance(two, _pd.Series)\n"
              "assert isinstance(two.index, _pd.MultiIndex)\n"
              "assert abs(two.loc[('tv', 'comedy')] - 1.0) < 1e-9",
              "A list of keys groups by their combination (a MultiIndex)."),
            q("Make `df3`: a copy of `df` with a column `dev_avg_rt` equal to each row's device mean runtime, via groupby transform.",
              "# df3 = ...",
              "df3 = df.assign(dev_avg_rt=df.groupby('device')['runtime'].transform('mean'))",
              "assert 'dev_avg_rt' in df3.columns\n"
              "assert abs(df3.loc[0, 'dev_avg_rt'] - 75.0) < 1e-9\n"
              "assert len(df3) == len(df)",
              "transform returns a value per original row, not per group."),
            q("Make `idx_top`: the device with the highest completion rate.",
              "# idx_top = ...",
              "idx_top = df.groupby('device')['completed'].mean().idxmax()",
              "assert idx_top == 'web'",
              "idxmax returns the index label of the maximum."),
         ]),
    # ---------------------------------------------------------------- Day 5 --
    dict(num=5, slug="pandas_iii", title="Pandas III: dates, categoricals, cleaning",
         topic="merge, assign and map, datetime, categoricals, fillna, drop_duplicates, clip, rename, sort",
         builders=[BUILD_NUMPY, BUILD_PANDAS], extra="",
         spaced=[SR["pd_rate_device"], SR["pd_named"], SR["np_argsort"], SR["np_unique"]],
         today=[
            q("Make `merged`: `df` left-joined with `tier` on `genre`.",
              "# merged = ...",
              "merged = df.merge(tier, on='genre', how='left')",
              "assert len(merged) == 10\n"
              "assert merged.loc[0, 'tier'] == 'A'\n"
              "assert merged.loc[3, 'tier'] == 'B'\n"
              "assert merged.loc[7, 'tier'] == 'C'",
              "A left merge keeps all left rows, fills misses with NaN."),
            q("Make `df2`: a copy of `df` with `dev_code` mapping tv->T, mobile->M, web->W, tablet->B. Leave `df` unchanged.",
              "# df2 = ...",
              "df2 = df.assign(dev_code=df['device'].map({'tv':'T','mobile':'M','web':'W','tablet':'B'}))",
              "assert df2.loc[0, 'dev_code'] == 'T'\n"
              "assert 'dev_code' not in df.columns",
              "assign returns a copy, map recodes values."),
            q("From `ts_raw` make `parsed` (datetime) and `months` (the month number of each).",
              "# parsed = ...\n# months = ...",
              "parsed = pd.to_datetime(ts_raw)\nmonths = parsed.dt.month",
              "assert np.issubdtype(parsed.dtype, np.datetime64)\n"
              "assert months.tolist() == [1, 2, 3]",
              "to_datetime parses, the .dt accessor pulls parts."),
            q("Make `dow`: the weekday name of each date in `parsed` (or reparse `ts_raw`).",
              "# dow = ...",
              "dow = pd.to_datetime(ts_raw).dt.day_name()",
              "assert dow.iloc[0] == 'Thursday'",
              "2026-01-01 is a Thursday, so day_name gives 'Thursday'."),
            q("Make `dev_cat`: the `device` column of `df` as a pandas category dtype.",
              "# dev_cat = ...",
              "dev_cat = df['device'].astype('category')",
              "assert str(dev_cat.dtype) == 'category'",
              "astype('category') saves memory and signals intent."),
            q("Make `clean`: a copy of `df` with `buffering` median-filled and `runtime` clipped to max 150.",
              "# clean = ...",
              "clean = df.assign(buffering=df['buffering'].fillna(df['buffering'].median()), runtime=df['runtime'].clip(upper=150))",
              "assert clean['buffering'].isna().sum() == 0\n"
              "assert clean.loc[8, 'runtime'] == 150\n"
              "assert clean.loc[3, 'buffering'] == 1.0\n"
              "assert len(clean) == len(df)",
              "fillna imputes, clip(upper=...) caps outliers."),
            q("Make `deduped`: `dup_df` with exact duplicate rows removed.",
              "# deduped = ...",
              "deduped = dup_df.drop_duplicates()",
              "assert len(dup_df) == 4\n"
              "assert len(deduped) == 3\n"
              "assert deduped.duplicated().sum() == 0",
              "drop_duplicates keeps the first of each repeated row."),
            q("Make `gfill`: the `genre` column of `df` with missing filled by the string 'unknown'.",
              "# gfill = ...",
              "gfill = df['genre'].fillna('unknown')",
              "assert gfill.isna().sum() == 0\n"
              "assert (gfill == 'unknown').sum() == 1",
              "fillna takes a constant for categorical gaps."),
            q("Make `ren`: `df` with the `runtime` column renamed to `minutes`.",
              "# ren = ...",
              "ren = df.rename(columns={'runtime': 'minutes'})",
              "assert 'minutes' in ren.columns\n"
              "assert 'runtime' not in ren.columns",
              "rename(columns=mapping) relabels columns."),
            q("Make `top3`: the 3 rows of `df` with the largest runtime, highest first.",
              "# top3 = ...",
              "top3 = df.sort_values('runtime', ascending=False).head(3)",
              "assert len(top3) == 3\n"
              "assert top3.iloc[0]['runtime'] == 200",
              "sort_values then head takes the top rows."),
            q("Make `clipped_lo`: `df['buffering']` with negatives impossible by clipping the lower bound at 0 (already non-negative, confirm no change in count).",
              "# clipped_lo = ...",
              "clipped_lo = df['buffering'].clip(lower=0)",
              "assert clipped_lo.min() >= 0\n"
              "assert clipped_lo.isna().sum() == df['buffering'].isna().sum()",
              "clip(lower=...) floors values, leaving NaN untouched."),
         ]),
    # ---------------------------------------------------------------- Day 6 --
    dict(num=6, slug="sklearn_i", title="scikit-learn I: estimator API, split, metrics",
         topic="train_test_split, fit and predict, predict_proba, thresholds, classification metrics",
         builders=[BUILD_NUMPY, BUILD_PANDAS, BUILD_MODEL], extra="",
         spaced=[SR["pd_map"], SR["pd_merge"], SR["pd_clean"], SR["pd_filter"]],
         today=[
            q("Make a stratified 80/20 split of `Xn` and `y` (random_state=0). Assign to `a_tr, a_te, b_tr, b_te`.",
              "# a_tr, a_te, b_tr, b_te = ...",
              "a_tr, a_te, b_tr, b_te = train_test_split(Xn, y, test_size=0.20, stratify=y, random_state=0)",
              "assert len(a_tr) == 160 and len(a_te) == 40\n"
              "assert abs(b_tr.mean() - b_te.mean()) < 0.05",
              "stratify=y keeps the class balance in both parts."),
            q("Make `n_train`: the number of rows in `Xn_tr`.",
              "# n_train = ...",
              "n_train = len(Xn_tr)",
              "assert n_train == 160",
              "A 0.20 test split of 200 rows leaves 160 for training."),
            q("Make `yb`: the value counts of `y` (both classes).",
              "# yb = ...",
              "yb = y.value_counts()",
              "assert int(yb.sum()) == 200\n"
              "assert len(yb) == 2",
              "value_counts tallies each class."),
            q("Fit a LogisticRegression on (`Xn_tr`, `yn_tr`) as `model`, then make `preds` on `Xn_te`.",
              "# model = ...\n# preds = ...",
              "model = LogisticRegression(max_iter=1000).fit(Xn_tr, yn_tr)\npreds = model.predict(Xn_te)",
              "assert hasattr(model, 'coef_')\n"
              "assert np.asarray(preds).shape == yn_te.shape\n"
              "assert set(np.asarray(preds).tolist()) <= {0, 1}",
              "fit(X, y) then predict(X), the estimator API."),
            q("Make `proba`: the class-1 probabilities on `Xn_te` from `model`.",
              "# proba = ...",
              "proba = model.predict_proba(Xn_te)[:, 1]",
              "proba = np.asarray(proba)\n"
              "assert proba.shape == yn_te.shape\n"
              "assert proba.min() >= 0 and proba.max() <= 1",
              "predict_proba returns a column per class, take index 1."),
            q("Make `one_pred`: the predicted class for just the first test row `Xn_te[:1]`.",
              "# one_pred = ...",
              "one_pred = model.predict(Xn_te[:1])",
              "assert np.asarray(one_pred).shape == (1,)\n"
              "assert set(np.asarray(one_pred).tolist()) <= {0, 1}",
              "Predict on a 2D slice of one row to keep the shape."),
            q("Make `acc`, `roc`, `pr`: accuracy (from `preds`), ROC-AUC and average precision (from `proba`), vs `yn_te`.",
              "# acc, roc, pr = ...",
              "acc = accuracy_score(yn_te, preds)\nroc = roc_auc_score(yn_te, proba)\npr = average_precision_score(yn_te, proba)",
              "assert 0 <= acc <= 1 and 0 <= pr <= 1\n"
              "assert roc > 0.5",
              "Threshold metrics use labels, ranking metrics use scores."),
            q("Make `prec`, `rec`, `f1`: precision, recall and F1 of `preds` vs `yn_te`.",
              "# prec, rec, f1 = ...",
              "prec = precision_score(yn_te, preds)\nrec = recall_score(yn_te, preds)\nf1 = f1_score(yn_te, preds)",
              "assert 0 <= prec <= 1 and 0 <= rec <= 1 and 0 <= f1 <= 1",
              "Precision is of the predicted positives, recall is of the actual positives."),
            q("Make `preds_30`: class predictions on `Xn_te` using a 0.30 probability threshold on `proba`.",
              "# preds_30 = ...",
              "preds_30 = (proba >= 0.30).astype(int)",
              "preds_30 = np.asarray(preds_30)\n"
              "assert preds_30.shape == yn_te.shape\n"
              "assert set(preds_30.tolist()) <= {0, 1}\n"
              "assert preds_30.sum() >= np.asarray(preds).sum()",
              "A lower threshold labels more rows positive than the default 0.5."),
            q("Make `cm`: the confusion matrix for `yn_te` vs `preds`.",
              "# cm = ...",
              "cm = confusion_matrix(yn_te, preds)",
              "assert cm.shape == (2, 2)\n"
              "assert int(cm.sum()) == len(yn_te)",
              "Rows are true classes, columns are predicted."),
         ]),
    # ---------------------------------------------------------------- Day 7 --
    dict(num=7, slug="eda_routine", title="EDA as a repeatable routine",
         topic="shapes, dtypes, missingness, balance, cardinality, duplicates, leakage suspects",
         builders=[BUILD_NUMPY, BUILD_PANDAS, BUILD_MODEL], extra="",
         spaced=[SR["sk_fit_proba"], SR["sk_accuracy"], SR["pd_rate_device"], SR["pd_named"]],
         today=[
            q("Make `shape` (of `mdf`) and `n_str` (how many columns of `mdf` are non-numeric).",
              "# shape = ...\n# n_str = ...",
              "shape = mdf.shape\nn_str = mdf.select_dtypes(exclude='number').shape[1]",
              "assert shape == (200, 7)\n"
              "assert int(n_str) == 3",
              "select_dtypes(exclude='number') isolates user_id, device, genre."),
            q("Make `n_num`: how many columns of `mdf` are numeric.",
              "# n_num = ...",
              "n_num = mdf.select_dtypes(include='number').shape[1]",
              "assert int(n_num) == 4",
              "runtime, tenure, watch_frac and completed are numeric."),
            q("Make `miss`: fraction missing per column of `mdf`, sorted high to low.",
              "# miss = ...",
              "miss = mdf.isna().mean().sort_values(ascending=False)",
              "assert miss.iloc[0] > 0\n"
              "assert miss['device'] > 0 and miss['runtime'] > 0\n"
              "assert miss['completed'] == 0",
              "Sort to see the worst columns first."),
            q("Make `n_missing_cols`: how many columns of `mdf` have at least one missing value.",
              "# n_missing_cols = ...",
              "n_missing_cols = int((mdf.isna().sum() > 0).sum())",
              "assert n_missing_cols == 2",
              "device and runtime are the only columns with gaps."),
            q("Make `balance`: the normalized class balance of `mdf['completed']`.",
              "# balance = ...",
              "balance = mdf['completed'].value_counts(normalize=True)",
              "assert abs(balance.sum() - 1.0) < 1e-9\n"
              "assert len(balance) == 2\n"
              "assert balance.min() < 0.5",
              "value_counts(normalize=True) shows the positive share."),
            q("Make `card`: the number of unique `user_id` values in `mdf`.",
              "# card = ...",
              "card = mdf['user_id'].nunique()",
              "assert card == 40",
              "A high distinct count flags an id column."),
            q("Make `top_dev`: the most common `device` value in `mdf`.",
              "# top_dev = ...",
              "top_dev = mdf['device'].value_counts().idxmax()",
              "assert top_dev == 'tv'",
              "value_counts().idxmax() returns the mode label."),
            q("Make `n_dup`: the number of fully duplicated rows in `mdf`.",
              "# n_dup = ...",
              "n_dup = int(mdf.duplicated().sum())",
              "assert n_dup == 0",
              "Always check duplicated().sum(), even when it is 0."),
            q("Make `wf_corr`: the correlation between `watch_frac` and `completed` in `mdf`.",
              "# wf_corr = ...",
              "wf_corr = mdf['watch_frac'].corr(mdf['completed'])",
              "assert wf_corr > 0.5",
              "A near-perfect correlation with the target marks a leak."),
            q("Make `leaks`: a list of `mdf` columns that cannot be features (post-outcome or an id). Include the post-outcome one.",
              "# leaks = ...",
              "leaks = ['watch_frac', 'user_id']",
              "assert isinstance(leaks, list)\n"
              "assert 'watch_frac' in leaks",
              "watch_frac is set from the label, so it cannot exist at prediction time."),
            q("Make `desc`: describe() of the `runtime` and `tenure` columns of `mdf`.",
              "# desc = ...",
              "desc = mdf[['runtime', 'tenure']].describe()",
              "assert 'mean' in desc.index\n"
              "assert desc.shape[0] == 8",
              "describe() returns count, mean, std, min, quartiles and max."),
         ]),
    # ---------------------------------------------------------------- Day 8 --
    dict(num=8, slug="pipeline", title="Pipeline and ColumnTransformer",
         topic="ColumnTransformer, Pipeline, leakage-safe preprocessing, consistent columns",
         builders=[BUILD_NUMPY, BUILD_PANDAS, BUILD_MODEL], extra="",
         spaced=[SR["eda_balance"], SR["eda_leaks"], SR["pd_clean"], SR["np_standardize"]],
         today=[
            q("Build `pre`: a ColumnTransformer that median-imputes and scales `NUM_COLS`, and most-frequent-imputes and one-hot-encodes (handle_unknown='ignore') `CAT_COLS`.",
              "# pre = ...",
              "pre = ColumnTransformer([\n"
              "    ('num', Pipeline([('i', SimpleImputer(strategy='median')), ('s', StandardScaler())]), NUM_COLS),\n"
              "    ('cat', Pipeline([('i', SimpleImputer(strategy='most_frequent')), ('o', OneHotEncoder(handle_unknown='ignore'))]), CAT_COLS),\n"
              "])",
              "from sklearn.compose import ColumnTransformer as _CT\n"
              "assert isinstance(pre, _CT)\n"
              "_o = pre.fit(Xtr).transform(Xte)\n"
              "_a = _o.toarray() if hasattr(_o, 'toarray') else _o\n"
              "assert _a.shape[0] == len(Xte) and _a.shape[1] > len(NUM_COLS)\n"
              "assert np.isnan(_a).sum() == 0",
              "ColumnTransformer sends each column group to its own steps, and imputation leaves no NaN."),
            q("Build `pipe`: a Pipeline of your `pre` then LogisticRegression(max_iter=1000, class_weight='balanced'). Fit on (`Xtr`, `ytr`).",
              "# pipe = ...",
              "pipe = Pipeline([('pre', pre), ('clf', LogisticRegression(max_iter=1000, class_weight='balanced'))]).fit(Xtr, ytr)",
              "from sklearn.pipeline import Pipeline as _P\n"
              "from sklearn.compose import ColumnTransformer as _CT\n"
              "assert isinstance(pipe, _P)\n"
              "assert any(isinstance(s, _CT) for s in pipe.named_steps.values())\n"
              "assert pipe.predict(Xte).shape == yte.shape",
              "A Pipeline chains preprocessing and the model as one estimator."),
            q("Make `Xt_tr`: `Xtr` transformed by a fitted `pre` (as a dense or sparse matrix) and confirm its row count.",
              "# Xt_tr = ...",
              "Xt_tr = pre.fit(Xtr).transform(Xtr)",
              "assert Xt_tr.shape[0] == len(Xtr)",
              "Fitting then transforming the train set keeps the row count."),
            q("Make `n_features_out`: the number of columns `pre` produces after fitting on `Xtr`.",
              "# n_features_out = ...",
              "n_features_out = pre.fit(Xtr).transform(Xtr).shape[1]",
              "_w = pre.fit(Xtr).transform(Xtr).shape[1]\n"
              "assert n_features_out == _w",
              "Numeric columns stay, each categorical becomes its one-hot width."),
            q("Make `w_tr`, `w_te`: the transformed column counts of `Xtr` and `Xte` from the same fitted `pre`. They must match.",
              "# w_tr, w_te = ...",
              "pre.fit(Xtr)\nw_tr = pre.transform(Xtr).shape[1]\nw_te = pre.transform(Xte).shape[1]",
              "assert w_tr == w_te",
              "handle_unknown='ignore' keeps the test columns aligned with train."),
            q("Build `pre_num`: a ColumnTransformer that only scales `NUM_COLS` (drop the rest). Confirm its output width.",
              "# pre_num = ...",
              "pre_num = ColumnTransformer([('num', StandardScaler(), NUM_COLS)], remainder='drop')",
              "_o = pre_num.fit_transform(Xtr)\n"
              "_a = _o.toarray() if hasattr(_o, 'toarray') else _o\n"
              "assert _a.shape[1] == len(NUM_COLS)",
              "remainder='drop' discards unlisted columns, so only the 2 numerics remain."),
            q("Make `pipe_proba`: class-1 probabilities from `pipe` on `Xte`.",
              "# pipe_proba = ...",
              "pipe_proba = pipe.predict_proba(Xte)[:, 1]",
              "pipe_proba = np.asarray(pipe_proba)\n"
              "assert pipe_proba.shape == yte.shape\n"
              "assert pipe_proba.min() >= 0 and pipe_proba.max() <= 1",
              "The whole pipe exposes predict_proba like any classifier."),
            q("Make `reason`: the single word completing 'a Pipeline avoids preprocessing leakage because the imputer and scaler are fit on the ___ split only'.",
              "# reason = ...",
              "reason = 'train'",
              "assert reason.strip().lower() == 'train'",
              "Inside cross-validation the Pipeline refits on each train fold."),
            q("Make `cw`: the LogisticRegression setting (a string) that reweights classes for an imbalanced target.",
              "# cw = ...",
              "cw = 'balanced'",
              "assert cw == 'balanced'",
              "class_weight='balanced' upweights the rare class."),
            q("Make `test_preds`: `pipe` predictions on `Xte`.",
              "# test_preds = ...",
              "test_preds = pipe.predict(Xte)",
              "assert np.asarray(test_preds).shape == yte.shape\n"
              "assert set(np.asarray(test_preds).tolist()) <= {0, 1}",
              "The fitted Pipeline transforms then predicts in one call."),
         ]),
    # ---------------------------------------------------------------- Day 9 --
    dict(num=9, slug="cross_validation", title="Cross-validation and model comparison",
         topic="StratifiedKFold, cross_val_score, cross_validate, scoring choice, baselines",
         builders=[BUILD_NUMPY, BUILD_PANDAS, BUILD_MODEL], extra=PIPE_EXTRA,
         spaced=[SR["pipe_pre"], SR["pipe_pipe"], SR["sk_accuracy"], SR["np_argsort"]],
         today=[
            q("Make `cv`: a StratifiedKFold with 5 splits, shuffle=True, random_state=0.",
              "# cv = ...",
              "cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)",
              "from sklearn.model_selection import StratifiedKFold as _SKF\n"
              "assert isinstance(cv, _SKF)\n"
              "assert cv.get_n_splits() == 5",
              "Stratified folds keep the class balance in every fold."),
            q("Make `scores`: 5-fold cross_val_score of `pipe` on (`X`, `y`) with `cv` and scoring='average_precision'.",
              "# scores = ...",
              "scores = cross_val_score(pipe, X, y, cv=cv, scoring='average_precision')",
              "scores = np.asarray(scores)\n"
              "assert scores.shape == (5,)\n"
              "assert scores.min() >= 0 and scores.max() <= 1",
              "cross_val_score refits the whole pipe per fold."),
            q("Make `mean_s`, `std_s`: the mean and standard deviation of `scores`.",
              "# mean_s, std_s = ...",
              "mean_s, std_s = scores.mean(), scores.std()",
              "assert 0 <= mean_s <= 1 and std_s >= 0\n"
              "assert abs(mean_s - scores.mean()) < 1e-9",
              "Report mean and spread, never one split."),
            q("Make `scores_roc`: 5-fold cross_val_score of `pipe` with scoring='roc_auc'.",
              "# scores_roc = ...",
              "scores_roc = cross_val_score(pipe, X, y, cv=cv, scoring='roc_auc')",
              "scores_roc = np.asarray(scores_roc)\n"
              "assert scores_roc.shape == (5,)\n"
              "assert scores_roc.mean() > 0.5",
              "roc_auc is a second ranking metric to report alongside PR-AUC."),
            q("Make `metric`: the scoring string for an imbalanced binary target where ranking positives matters.",
              "# metric = ...",
              "metric = 'average_precision'",
              "assert metric in {'average_precision', 'roc_auc'}",
              "PR-AUC (average_precision) suits rare positives."),
            q("Make `scores_acc`: 5-fold cross_val_score of `pipe` with scoring='accuracy'.",
              "# scores_acc = ...",
              "scores_acc = cross_val_score(pipe, X, y, cv=cv, scoring='accuracy')",
              "scores_acc = np.asarray(scores_acc)\n"
              "assert scores_acc.shape == (5,)\n"
              "assert scores_acc.min() >= 0 and scores_acc.max() <= 1",
              "Accuracy is reported too, but it can mislead under imbalance."),
            q("Make `cv_kfold`: a plain KFold with 5 splits (no stratification).",
              "# cv_kfold = ...",
              "cv_kfold = KFold(n_splits=5, shuffle=True, random_state=0)",
              "from sklearn.model_selection import KFold as _KF\n"
              "assert isinstance(cv_kfold, _KF)\n"
              "assert cv_kfold.get_n_splits() == 5",
              "KFold ignores the label balance, so stratify when classes are rare."),
            q("Make `cvr`: cross_validate of `pipe` on (`X`,`y`) with `cv` and scoring=['roc_auc','average_precision'].",
              "# cvr = ...",
              "cvr = cross_validate(pipe, X, y, cv=cv, scoring=['roc_auc', 'average_precision'])",
              "assert 'test_roc_auc' in cvr and 'test_average_precision' in cvr\n"
              "assert len(cvr['test_roc_auc']) == 5",
              "cross_validate returns a dict with one key per scorer."),
            q("Make `dummy_scores` (same cv and scoring, DummyClassifier most_frequent) and `beats` (True if `pipe` mean beats it).",
              "# dummy_scores = ...\n# beats = ...",
              "dummy_scores = cross_val_score(DummyClassifier(strategy='most_frequent'), X, y, cv=cv, scoring='average_precision')\n"
              "beats = scores.mean() > dummy_scores.mean()",
              "assert np.asarray(dummy_scores).shape == (5,)\n"
              "assert beats is True or beats == True",
              "A model earns its place only by beating the trivial baseline."),
            q("Make `winner`: the string 'pipe' or 'dummy' for whichever has the higher mean average_precision. Compute both self-contained.",
              "# winner = ...",
              "_s = cross_val_score(pipe, X, y, cv=cv, scoring='average_precision')\n"
              "_d = cross_val_score(DummyClassifier(strategy='most_frequent'), X, y, cv=cv, scoring='average_precision')\n"
              "winner = 'pipe' if _s.mean() > _d.mean() else 'dummy'",
              "assert winner == 'pipe'",
              "The model should clear the baseline on the honest metric."),
         ]),
    # --------------------------------------------------------------- Day 10 --
    dict(num=10, slug="capstone", title="Capstone: cumulative recall + end to end",
         topic="a sample across Days 1 to 9 plus a small end-to-end build",
         builders=[BUILD_NUMPY, BUILD_PANDAS, BUILD_MODEL], extra=PIPE_EXTRA,
         spaced=[],
         today=[
            q("Make `Z`: columns of `M` standardized to mean 0, std 1.",
              "# Z = ...",
              "Z = (M - M.mean(axis=0)) / M.std(axis=0)",
              "assert np.allclose(Z.mean(axis=0), 0, atol=1e-9) and np.allclose(Z.std(axis=0), 1, atol=1e-9)",
              "Broadcasting a column stat across rows."),
            q("SELECT the elements of `M` greater than 5 into `big` (exact length and contents matter).",
              "# big = ...",
              "big = M[M > 5]",
              "assert big.shape == (6,)\n"
              "assert np.array_equal(np.sort(big), [6, 7, 8, 9, 10, 11])",
              "A threshold mask selects, it does not replace."),
            q("SELECT the elements of `M` with the compound mask greater than 2 AND less than 9 into `mids`.",
              "# mids = ...",
              "mids = M[(M > 2) & (M < 9)]",
              "assert mids.shape == (6,)\n"
              "assert np.array_equal(np.sort(mids), [3, 4, 5, 6, 7, 8])",
              "Compound masks with & and parentheses."),
            q("Make `D`: the (2,3) Euclidean distance matrix between `PTS_A` and `PTS_B`, no loop.",
              "# D = ...",
              "D = np.sqrt(((PTS_A[:, None, :] - PTS_B[None, :, :]) ** 2).sum(axis=2))",
              "assert D.shape == (2, 3)\n"
              "assert np.allclose(D, [[1.0, np.sqrt(8), 0.0], [1.0, np.sqrt(2), np.sqrt(2)]])",
              "New axes make the subtraction broadcast."),
            q("Make `order_desc`: indices sorting `v` largest to smallest.",
              "# order_desc = ...",
              "order_desc = v.argsort()[::-1]",
              "order_desc = np.asarray(order_desc)\n"
              "assert sorted(order_desc.tolist()) == list(range(len(v)))\n"
              "assert np.all(np.diff(v[order_desc]) <= 0)",
              "argsort then reverse."),
            q("Make `miss`: the fraction missing per column of `df`.",
              "# miss = ...",
              "miss = df.isna().mean()",
              "assert abs(miss['buffering'] - 0.2) < 1e-9 and miss['runtime'] == 0",
              "isna().mean() per column."),
            q("Make `rate_by_device`: completion rate per `device` in `df`, sorted high to low.",
              "# rate_by_device = ...",
              "rate_by_device = df.groupby('device')['completed'].mean().sort_values(ascending=False)",
              "assert abs(rate_by_device['tv'] - 0.75) < 1e-9 and abs(rate_by_device['web'] - 1.0) < 1e-9",
              "groupby, mean the target, sort."),
            q("Make `summary`: grouped by `device`, columns `n` and `avg_runtime`. Named aggregation.",
              "# summary = ...",
              "summary = df.groupby('device').agg(n=('completed', 'size'), avg_runtime=('runtime', 'mean'))",
              "assert list(summary.columns) == ['n', 'avg_runtime']\n"
              "assert summary.loc['tv', 'n'] == 4 and abs(summary.loc['tv', 'avg_runtime'] - 75.0) < 1e-9",
              "Named aggregation."),
            q("Make `clean`: a copy of `df` with `buffering` median-filled and `runtime` clipped to max 150.",
              "# clean = ...",
              "clean = df.assign(buffering=df['buffering'].fillna(df['buffering'].median()), runtime=df['runtime'].clip(upper=150))",
              "assert clean['buffering'].isna().sum() == 0\n"
              "assert clean.loc[8, 'runtime'] == 150 and clean.loc[3, 'buffering'] == 1.0",
              "fillna then clip, on a copy."),
            q("Make `merged`: `df` left-joined with `tier` on `genre`.",
              "# merged = ...",
              "merged = df.merge(tier, on='genre', how='left')",
              "assert len(merged) == 10\n"
              "assert merged.loc[0, 'tier'] == 'A' and merged.loc[3, 'tier'] == 'B'",
              "Left merge keeps every left row."),
            q("From `ts_raw` make `months`: the month number of each parsed date.",
              "# months = ...",
              "months = pd.to_datetime(ts_raw).dt.month",
              "assert months.tolist() == [1, 2, 3]",
              "to_datetime then the .dt accessor."),
            q("Make a stratified 80/20 split of `Xn`, `y` (random_state=0). Assign to `a_tr, a_te, b_tr, b_te`.",
              "# a_tr, a_te, b_tr, b_te = ...",
              "a_tr, a_te, b_tr, b_te = train_test_split(Xn, y, test_size=0.20, stratify=y, random_state=0)",
              "assert len(a_tr) == 160 and len(a_te) == 40",
              "stratify preserves the balance."),
            q("Make `leaks`: a list of `mdf` columns that cannot be features. Include the post-outcome one.",
              "# leaks = ...",
              "leaks = ['watch_frac', 'user_id']",
              "assert isinstance(leaks, list) and 'watch_frac' in leaks",
              "watch_frac is derived from the label."),
            q("Make `balance`: the normalized class balance of `mdf['completed']`.",
              "# balance = ...",
              "balance = mdf['completed'].value_counts(normalize=True)",
              "assert abs(balance.sum() - 1.0) < 1e-9 and len(balance) == 2 and balance.min() < 0.5",
              "value_counts(normalize=True)."),
            q("Build `pre2`: the leakage-safe ColumnTransformer (median+scale `NUM_COLS`, most_frequent+one-hot `CAT_COLS`, handle_unknown='ignore').",
              "# pre2 = ...",
              "pre2 = ColumnTransformer([\n"
              "    ('num', Pipeline([('i', SimpleImputer(strategy='median')), ('s', StandardScaler())]), NUM_COLS),\n"
              "    ('cat', Pipeline([('i', SimpleImputer(strategy='most_frequent')), ('o', OneHotEncoder(handle_unknown='ignore'))]), CAT_COLS),\n"
              "])",
              "from sklearn.compose import ColumnTransformer as _CT\n"
              "assert isinstance(pre2, _CT)\n"
              "_o = pre2.fit(Xtr).transform(Xte)\n"
              "_a = _o.toarray() if hasattr(_o, 'toarray') else _o\n"
              "assert _a.shape[0] == len(Xte) and np.isnan(_a).sum() == 0",
              "Preprocessing inside the transformer fits on train folds only."),
            q("Make `scores`: 5-fold cross_val_score of `pipe` on (`X`,`y`) with StratifiedKFold and scoring='average_precision'.",
              "# scores = ...",
              "scores = cross_val_score(pipe, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=0), scoring='average_precision')",
              "scores = np.asarray(scores)\n"
              "assert scores.shape == (5,) and scores.min() >= 0 and scores.max() <= 1",
              "cross_val_score with a stratified cv and the honest metric."),
            q("Make `result`: a dict with 'mean_ap' (5-fold mean average_precision of `pipe`) and 'beats_dummy' (True if it beats a most_frequent dummy). Self-contained.",
              "# result = ...",
              "_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)\n"
              "_s = cross_val_score(pipe, X, y, cv=_cv, scoring='average_precision')\n"
              "_d = cross_val_score(DummyClassifier(strategy='most_frequent'), X, y, cv=_cv, scoring='average_precision')\n"
              "result = {'mean_ap': float(_s.mean()), 'beats_dummy': bool(_s.mean() > _d.mean())}",
              "assert 0 <= result['mean_ap'] <= 1\n"
              "assert result['beats_dummy'] is True",
              "The whole honest loop: split-safe pipe, stratified CV, right metric, beat the baseline."),
         ]),
]


# ---- notebook assembly ------------------------------------------------------
def preamble_code(day):
    blocks = list(day["builders"])
    if day.get("extra"):
        blocks.append(day["extra"])
    body = "\n\n".join(blocks)
    return "# Preamble: run this first. Builds the seeded data for this quiz.\n" + body + "\n\nprint('preamble loaded')"


def wrapped_check(check_src):
    indented = "\n".join("    " + line for line in check_src.splitlines())
    return "# Grade your answer: run this cell.\ntry:\n" + indented + '\n    print("PASS")\nexcept Exception as _e:\n    print("FAIL:", repr(_e))'


def intro_cell(day):
    return new_markdown_cell(
        f"# Day {day['num']} quiz: {day['title']}\n\n"
        f"Topic: {day['topic']}.\n\n"
        "How to use:\n"
        "1. Run the preamble cell once.\n"
        "2. For each question, write your answer in the empty cell, then run the check cell for PASS or FAIL.\n"
        "3. No peeking: open the matching notebook in `solutions/` only after you attempt.\n"
        "4. Spaced recall comes first, then today's new material.")


def question_cells(item, index):
    cells = [new_markdown_cell(f"**Q{index}.** {item['prompt']}")]
    cells.append(new_code_cell(item["stub"]))
    cells.append(new_code_cell(wrapped_check(item["check"])))
    return cells


def solution_cells(item, index):
    cells = [new_markdown_cell(f"**Q{index}.** {item['prompt']}")]
    cells.append(new_code_cell(item["solution"]))
    cells.append(new_markdown_cell(f"Idiom: {item['note']}"))
    return cells


def build_quiz(day):
    nb = new_notebook()
    cells = [intro_cell(day), new_code_cell(preamble_code(day))]
    idx = 1
    if day["spaced"]:
        cells.append(new_markdown_cell("## Spaced recall (from earlier days)"))
        for item in day["spaced"]:
            cells += question_cells(item, idx)
            idx += 1
    cells.append(new_markdown_cell("## Today"))
    for item in day["today"]:
        cells += question_cells(item, idx)
        idx += 1
    nb["cells"] = cells
    return nb


def build_solutions(day):
    nb = new_notebook()
    cells = [new_markdown_cell(f"# Day {day['num']} solutions: {day['title']}\n\nReference answers. Attempt the quiz first."),
             new_code_cell(preamble_code(day))]
    idx = 1
    if day["spaced"]:
        cells.append(new_markdown_cell("## Spaced recall (from earlier days)"))
        for item in day["spaced"]:
            cells += solution_cells(item, idx)
            idx += 1
    cells.append(new_markdown_cell("## Today"))
    for item in day["today"]:
        cells += solution_cells(item, idx)
        idx += 1
    nb["cells"] = cells
    return nb


def verify(day):
    """Exec the preamble, then each solution and its check, confirming PASS."""
    ns = {}
    exec(compile(preamble_code(day), "<preamble>", "exec"), ns)
    items = list(day["spaced"]) + list(day["today"])
    for n, item in enumerate(items, start=1):
        exec(compile(item["solution"], f"<day{day['num']}_q{n}_sol>", "exec"), ns)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(wrapped_check(item["check"]), f"<day{day['num']}_q{n}_chk>", "exec"), ns)
        out = buf.getvalue()
        if "PASS" not in out or "FAIL" in out:
            raise AssertionError(f"Day {day['num']} Q{n} check did not pass. Output: {out.strip()}")
    return len(items)


def main():
    os.makedirs(SOLUTIONS_DIR, exist_ok=True)
    total = 0
    for day in DAYS:
        count = verify(day)                      # prove every check passes first
        total += count
        quiz_nb = build_quiz(day)
        sol_nb = build_solutions(day)
        nbformat.validate(quiz_nb)
        nbformat.validate(sol_nb)
        base = f"day_{day['num']:02d}_{day['slug']}"
        with open(os.path.join(HERE, base + ".ipynb"), "w") as fh:
            nbformat.write(quiz_nb, fh)
        with open(os.path.join(SOLUTIONS_DIR, base + "_solutions.ipynb"), "w") as fh:
            nbformat.write(sol_nb, fh)
        n_today = len(day["today"])
        n_spaced = len(day["spaced"])
        print(f"Day {day['num']:>2} verified: {count} questions ({n_spaced} spaced + {n_today} today)  ->  {base}.ipynb")
    print(f"all quizzes verified ({total} questions across {len(DAYS)} days)")


if __name__ == "__main__":
    main()
