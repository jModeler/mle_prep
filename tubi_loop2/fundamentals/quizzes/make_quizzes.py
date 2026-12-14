"""
Generator for the daily spaced-repetition quiz notebooks (Days 1 to 10).

It builds, under this folder:
  - day_NN_<slug>.ipynb          one quiz per day (active recall, empty attempt cells)
  - solutions/day_NN_<slug>_solutions.ipynb   the matching reference answers

Design:
  - Active recall first. Each question is a markdown prompt, an empty attempt
    cell, then a self-check cell that prints PASS or FAIL.
  - Checks validate by property or by a baked expected value. They do not show
    the method, so the attempt stays a real test.
  - Solutions live in a separate notebook per day, never inline in the quiz.
  - Spaced repetition. From Day 2 on, each quiz opens with a short recall block
    pulling from earlier days on a 1/3/7-day cadence (Day N reviews N-1, N-3, N-7
    where those exist), then the new material for the day.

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
""".strip()

BUILD_MODEL = """
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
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
# QUESTION BANK, keyed by day. Each day lists spaced-recall then today.
# =============================================================================

# ---- reusable spaced-recall questions (distinct var names to avoid clashes) -
SR = {}

SR["numpy_standardize"] = q(
    "Standardize each column of `M` so every column has mean 0 and std 1. Assign to `Z_sr`.",
    "# Z_sr = ...",
    "Z_sr = (M - M.mean(axis=0)) / M.std(axis=0)",
    "assert Z_sr.shape == M.shape\n"
    "assert np.allclose(Z_sr.mean(axis=0), 0, atol=1e-9)\n"
    "assert np.allclose(Z_sr.std(axis=0), 1, atol=1e-9)",
    "Broadcast a (4,) column stat across the rows.")

SR["numpy_argsort"] = q(
    "Return the indices that sort `v` from largest to smallest. Assign to `order_sr`.",
    "# order_sr = ...",
    "order_sr = v.argsort()[::-1]",
    "order_sr = np.asarray(order_sr)\n"
    "assert len(order_sr) == len(v)\n"
    "assert sorted(order_sr.tolist()) == list(range(len(v)))\n"
    "assert np.all(np.diff(v[order_sr]) <= 0)",
    "argsort gives ascending indices, reverse for descending.")

SR["pandas_missing"] = q(
    "Build a Series of the fraction missing per column of `df`. Assign to `miss_sr`.",
    "# miss_sr = ...",
    "miss_sr = df.isna().mean()",
    "assert abs(miss_sr['buffering'] - 0.2) < 1e-9\n"
    "assert abs(miss_sr['device'] - 0.1) < 1e-9\n"
    "assert miss_sr['runtime'] == 0",
    "isna().mean() is the per-column missing fraction.")

SR["pandas_rate_by_device"] = q(
    "Completion rate (mean of `completed`) per `device` in `df`, sorted high to low. Assign to `rate_sr`.",
    "# rate_sr = ...",
    "rate_sr = df.groupby('device')['completed'].mean().sort_values(ascending=False)",
    "assert abs(rate_sr['tv'] - 0.75) < 1e-9\n"
    "assert rate_sr.iloc[0] == rate_sr.max()\n"
    "assert 'tv' in rate_sr.index",
    "groupby a key, mean the 0/1 target, sort.")

SR["pandas_map"] = q(
    "Add a column `dev_code` to a copy of `df` mapping tv->T, mobile->M, web->W, tablet->B. Assign to `df_sr`. Leave `df` unchanged.",
    "# df_sr = ...",
    "df_sr = df.assign(dev_code=df['device'].map({'tv':'T','mobile':'M','web':'W','tablet':'B'}))",
    "assert 'dev_code' in df_sr.columns\n"
    "assert df_sr.loc[0, 'dev_code'] == 'T'\n"
    "assert 'dev_code' not in df.columns",
    "assign returns a copy, map recodes values.")

SR["pandas_unique_counts"] = q(
    "Unique values of `v` and their counts. Assign to `vals_sr`, `counts_sr`.",
    "# vals_sr, counts_sr = ...",
    "vals_sr, counts_sr = np.unique(v, return_counts=True)",
    "assert int(np.asarray(counts_sr).sum()) == len(v)\n"
    "assert dict(zip(np.asarray(vals_sr).tolist(), np.asarray(counts_sr).tolist()))[1.0] == 2",
    "np.unique(return_counts=True) is numpy's value_counts.")

SR["sklearn_fit_proba"] = q(
    "Fit a LogisticRegression on (`Xn_tr`, `yn_tr`) and get the class-1 probabilities on `Xn_te`. Assign to `proba_sr`.",
    "# proba_sr = ...",
    "from sklearn.linear_model import LogisticRegression as _LR\n"
    "proba_sr = _LR(max_iter=1000).fit(Xn_tr, yn_tr).predict_proba(Xn_te)[:, 1]",
    "import numpy as _np\n"
    "proba_sr = _np.asarray(proba_sr)\n"
    "assert proba_sr.shape == yn_te.shape\n"
    "assert proba_sr.min() >= 0 and proba_sr.max() <= 1",
    "predict_proba returns both columns, take index 1 for the positive class.")

SR["sklearn_accuracy"] = q(
    "Fit a LogisticRegression on (`Xn_tr`, `yn_tr`) and compute its accuracy on `Xn_te`. Assign to `acc_sr`.",
    "# acc_sr = ...",
    "from sklearn.linear_model import LogisticRegression as _LR\n"
    "from sklearn.metrics import accuracy_score as _acc\n"
    "_m = _LR(max_iter=1000).fit(Xn_tr, yn_tr)\n"
    "acc_sr = _acc(yn_te, _m.predict(Xn_te))",
    "assert 0.0 <= acc_sr <= 1.0",
    "accuracy_score(y_true, y_pred).")

SR["eda_balance"] = q(
    "Normalized value counts of `mdf['completed']` (the class balance). Assign to `balance_sr`.",
    "# balance_sr = ...",
    "balance_sr = mdf['completed'].value_counts(normalize=True)",
    "assert abs(balance_sr.sum() - 1.0) < 1e-9\n"
    "assert len(balance_sr) == 2\n"
    "assert balance_sr.min() < 0.5",
    "value_counts(normalize=True) gives class shares.")

SR["pipeline_pre"] = q(
    "Build a ColumnTransformer `pre_sr`: median-impute + standard-scale `NUM_COLS`, most-frequent-impute + one-hot (handle_unknown='ignore') `CAT_COLS`.",
    "# pre_sr = ...",
    "pre_sr = ColumnTransformer([\n"
    "    ('num', Pipeline([('i', SimpleImputer(strategy='median')), ('s', StandardScaler())]), NUM_COLS),\n"
    "    ('cat', Pipeline([('i', SimpleImputer(strategy='most_frequent')), ('o', OneHotEncoder(handle_unknown='ignore'))]), CAT_COLS),\n"
    "])",
    "from sklearn.compose import ColumnTransformer as _CT\n"
    "assert isinstance(pre_sr, _CT)\n"
    "_out = pre_sr.fit(Xtr).transform(Xte)\n"
    "assert _out.shape[0] == len(Xte)\n"
    "assert _out.shape[1] > len(NUM_COLS)",
    "ColumnTransformer routes columns to their own preprocessing.")

DAYS = [
    # ---------------------------------------------------------------- Day 1 --
    dict(num=1, slug="numpy_i", title="NumPy I: arrays, indexing, broadcasting",
         topic="arrays and dtypes, reshape, fancy and boolean indexing, axis 0 vs 1, broadcasting",
         builders=[BUILD_NUMPY], extra="", spaced=[], today=[
            q("From `M` (shape (3,4)) make `flat` (1D, length 12) and `M2` (reshaped to (4,3)).",
              "# flat = ...\n# M2 = ...",
              "flat = M.reshape(-1)\nM2 = M.reshape(4, 3)",
              "assert flat.ndim == 1 and flat.size == 12\n"
              "assert M2.shape == (4, 3)\n"
              "assert abs(M2.sum() - M.sum()) < 1e-9",
              "reshape(-1) flattens, reshape(r, c) relays out."),
            q("Make `evens`: a 1D array of the even-valued elements of `M`.",
              "# evens = ...",
              "evens = M[M % 2 == 0]",
              "assert evens.ndim == 1\n"
              "assert set(evens.tolist()) == {0.0, 2.0, 4.0, 6.0, 8.0, 10.0}",
              "A boolean mask indexes out the matching elements."),
            q("Make `col_means`: the mean of each column of `M` (length 4).",
              "# col_means = ...",
              "col_means = M.mean(axis=0)",
              "assert col_means.shape == (4,)\n"
              "assert np.allclose(col_means, [4.0, 5.0, 6.0, 7.0])",
              "axis=0 collapses rows, one value per column."),
            q("Make `Z`: `M` standardized per column (each column mean 0, std 1), using broadcasting.",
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
              "assert np.allclose(picked, [[0, 1, 2, 3], [8, 9, 10, 11]])",
              "Fancy indexing with a list of row positions."),
         ]),
    # ---------------------------------------------------------------- Day 2 --
    dict(num=2, slug="numpy_ii", title="NumPy II: reductions, vectorization",
         topic="reductions, argmax and argsort, np.where, np.unique, pairwise distances",
         builders=[BUILD_NUMPY], extra="",
         spaced=[SR["numpy_standardize"]],
         today=[
            q("Make `total`, `avg`, `biggest`: the sum, mean and max of `v`.",
              "# total, avg, biggest = ...",
              "total, avg, biggest = v.sum(), v.mean(), v.max()",
              "assert abs(total - 25.0) < 1e-9\n"
              "assert abs(avg - 25.0 / 7) < 1e-9\n"
              "assert abs(biggest - 9.0) < 1e-9",
              "sum/mean/max are array methods."),
            q("Make `idx_max` (index of the largest value in `v`) and `order_desc` (indices sorting `v` largest to smallest).",
              "# idx_max = ...\n# order_desc = ...",
              "idx_max = v.argmax()\norder_desc = v.argsort()[::-1]",
              "assert idx_max == 5\n"
              "order_desc = np.asarray(order_desc)\n"
              "assert sorted(order_desc.tolist()) == list(range(len(v)))\n"
              "assert np.all(np.diff(v[order_desc]) <= 0)",
              "argmax for the position, argsort[::-1] for a descending order."),
            q("Make `capped`: same shape as `v`, each element kept if it is at most 4 else replaced with 4. No Python loop.",
              "# capped = ...",
              "capped = np.where(v <= 4, v, 4)",
              "assert capped.shape == v.shape\n"
              "assert np.all(capped <= 4)\n"
              "assert np.all(capped[v <= 4] == v[v <= 4])\n"
              "assert np.all(capped[v > 4] == 4)",
              "np.where(cond, a, b) selects elementwise."),
            q("Make `vals`, `counts`: the unique values of `v` and how often each occurs.",
              "# vals, counts = ...",
              "vals, counts = np.unique(v, return_counts=True)",
              "assert int(np.asarray(counts).sum()) == len(v)\n"
              "assert dict(zip(np.asarray(vals).tolist(), np.asarray(counts).tolist()))[1.0] == 2",
              "np.unique(return_counts=True) is numpy's value_counts."),
            q("Make `D`: the (2,3) Euclidean distance matrix between `PTS_A` and `PTS_B`, no Python loop.",
              "# D = ...",
              "D = np.sqrt(((PTS_A[:, None, :] - PTS_B[None, :, :]) ** 2).sum(axis=2))",
              "assert D.shape == (2, 3)\n"
              "assert abs(D[0, 2] - 0.0) < 1e-9\n"
              "assert abs(D[0, 0] - 1.0) < 1e-9\n"
              "assert abs(D[1, 1] - np.sqrt(2)) < 1e-9",
              "Insert new axes so the subtraction broadcasts to (2,3,2)."),
         ]),
    # ---------------------------------------------------------------- Day 3 --
    dict(num=3, slug="pandas_i", title="Pandas I: load, inspect, select, filter",
         topic="inspect, missing data, selection, boolean filtering",
         builders=[BUILD_NUMPY, BUILD_PANDAS], extra="",
         spaced=[SR["numpy_argsort"], SR["numpy_standardize"]],
         today=[
            q("Make `n_rows`, `n_cols`: the row and column counts of `df`.",
              "# n_rows, n_cols = ...",
              "n_rows, n_cols = df.shape",
              "assert n_rows == 10 and n_cols == 5",
              "df.shape is (rows, cols)."),
            q("Make `miss`: the fraction missing per column of `df`.",
              "# miss = ...",
              "miss = df.isna().mean()",
              "assert abs(miss['buffering'] - 0.2) < 1e-9\n"
              "assert abs(miss['device'] - 0.1) < 1e-9\n"
              "assert miss['runtime'] == 0",
              "isna().mean() averages the boolean missing mask."),
            q("Make `dev_counts`: counts of each `device`, missing values included as their own entry.",
              "# dev_counts = ...",
              "dev_counts = df['device'].value_counts(dropna=False)",
              "assert int(dev_counts.sum()) == 10\n"
              "assert dev_counts['tv'] == 4",
              "dropna=False keeps the NaN bucket, so the counts sum to 10."),
            q("Make `tv_completed`: rows of `df` where device is 'tv' AND completed is 1.",
              "# tv_completed = ...",
              "tv_completed = df[(df['device'] == 'tv') & (df['completed'] == 1)]",
              "assert len(tv_completed) == 3\n"
              "assert (tv_completed['device'] == 'tv').all()\n"
              "assert (tv_completed['completed'] == 1).all()",
              "Combine masks with & and wrap each in parentheses."),
            q("Make `mid`: rows of `df` where runtime is between 45 and 120 inclusive.",
              "# mid = ...",
              "mid = df[df['runtime'].between(45, 120)]",
              "assert len(mid) == 7\n"
              "assert mid['runtime'].between(45, 120).all()",
              "Series.between(a, b) is inclusive on both ends."),
         ]),
    # ---------------------------------------------------------------- Day 4 --
    dict(num=4, slug="pandas_ii", title="Pandas II: groupby and aggregation",
         topic="groupby, agg, named aggregation, size, multi-key groupby",
         builders=[BUILD_NUMPY, BUILD_PANDAS], extra="",
         spaced=[SR["pandas_missing"], SR["numpy_standardize"]],
         today=[
            q("Make `rate_by_device`: completion rate per `device`, sorted high to low.",
              "# rate_by_device = ...",
              "rate_by_device = df.groupby('device')['completed'].mean().sort_values(ascending=False)",
              "assert abs(rate_by_device['tv'] - 0.75) < 1e-9\n"
              "assert rate_by_device.iloc[0] == rate_by_device.max()",
              "groupby a key, mean the target, sort the result."),
            q("Make `n_by_genre`: the number of rows per `genre`.",
              "# n_by_genre = ...",
              "n_by_genre = df.groupby('genre').size()",
              "assert int(n_by_genre.sum()) == 9\n"
              "assert n_by_genre['comedy'] == 4",
              "groupby().size() counts rows per group, NaN keys dropped."),
            q("Make `summary`: grouped by `device`, a DataFrame with columns `n` (row count) and `avg_runtime` (mean runtime). Use named aggregation.",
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
              "assert rt.loc['comedy', 'count'] == 4",
              "Pass a list of funcs to agg for several stats at once."),
            q("Make `two`: completion rate grouped by `device` and `genre` together.",
              "# two = ...",
              "two = df.groupby(['device', 'genre'])['completed'].mean()",
              "import pandas as _pd\n"
              "assert isinstance(two.index, _pd.MultiIndex)",
              "A list of keys groups by their combination (a MultiIndex)."),
         ]),
    # ---------------------------------------------------------------- Day 5 --
    dict(num=5, slug="pandas_iii", title="Pandas III: dates, categoricals, cleaning",
         topic="merge, assign and map, datetime, categoricals, cleaning",
         builders=[BUILD_NUMPY, BUILD_PANDAS], extra="",
         spaced=[SR["pandas_rate_by_device"], SR["numpy_argsort"]],
         today=[
            q("Make `merged`: `df` left-joined with `tier` on `genre`.",
              "# merged = ...",
              "merged = df.merge(tier, on='genre', how='left')",
              "assert len(merged) == 10\n"
              "assert 'tier' in merged.columns\n"
              "assert merged.loc[0, 'tier'] == 'A'",
              "A left merge keeps all left rows, fills misses with NaN."),
            q("Make `df2`: a copy of `df` with new column `dev_code` mapping tv->T, mobile->M, web->W, tablet->B. Leave `df` unchanged.",
              "# df2 = ...",
              "df2 = df.assign(dev_code=df['device'].map({'tv':'T','mobile':'M','web':'W','tablet':'B'}))",
              "assert 'dev_code' in df2.columns\n"
              "assert df2.loc[0, 'dev_code'] == 'T'\n"
              "assert 'dev_code' not in df.columns",
              "assign returns a copy, map recodes values."),
            q("From `ts_raw` (date strings) make `parsed` (datetime) and `months` (the month number of each).",
              "# parsed = ...\n# months = ...",
              "parsed = pd.to_datetime(ts_raw)\nmonths = parsed.dt.month",
              "import numpy as _np\n"
              "assert _np.issubdtype(parsed.dtype, _np.datetime64)\n"
              "assert months.tolist() == [1, 2, 3]",
              "to_datetime parses, the .dt accessor pulls parts."),
            q("Make `dev_cat`: the `device` column of `df` as a pandas category dtype.",
              "# dev_cat = ...",
              "dev_cat = df['device'].astype('category')",
              "assert str(dev_cat.dtype) == 'category'",
              "astype('category') saves memory and signals intent."),
            q("Make `clean`: a copy of `df` with `buffering` NaN filled by its median and `runtime` clipped to a max of 150.",
              "# clean = ...",
              "clean = df.assign(buffering=df['buffering'].fillna(df['buffering'].median()), runtime=df['runtime'].clip(upper=150))",
              "assert clean['buffering'].isna().sum() == 0\n"
              "assert clean['runtime'].max() <= 150\n"
              "assert len(clean) == len(df)",
              "fillna imputes, clip(upper=...) caps outliers."),
         ]),
    # ---------------------------------------------------------------- Day 6 --
    dict(num=6, slug="sklearn_i", title="scikit-learn I: estimator API, split, metrics",
         topic="train_test_split, fit and predict, predict_proba, classification metrics",
         builders=[BUILD_PANDAS, BUILD_MODEL], extra="",
         spaced=[SR["pandas_map"], SR["pandas_rate_by_device"]],
         today=[
            q("Make a stratified 80/20 split of `Xn` and `y` with random_state=0. Assign to `a_tr, a_te, b_tr, b_te`.",
              "# a_tr, a_te, b_tr, b_te = ...",
              "a_tr, a_te, b_tr, b_te = train_test_split(Xn, y, test_size=0.20, stratify=y, random_state=0)",
              "assert len(a_tr) == 160 and len(a_te) == 40\n"
              "assert abs(b_tr.mean() - b_te.mean()) < 0.05",
              "stratify=y keeps the class balance in both parts."),
            q("Fit a LogisticRegression on (`Xn_tr`, `yn_tr`) as `model`, then make `preds`: its class predictions on `Xn_te`.",
              "# model = ...\n# preds = ...",
              "model = LogisticRegression(max_iter=1000).fit(Xn_tr, yn_tr)\npreds = model.predict(Xn_te)",
              "import numpy as _np\n"
              "assert hasattr(model, 'coef_')\n"
              "assert _np.asarray(preds).shape == yn_te.shape\n"
              "assert set(_np.asarray(preds).tolist()) <= {0, 1}",
              "fit(X, y) then predict(X), the sklearn estimator API."),
            q("Make `proba`: the predicted probability of class 1 on `Xn_te` from `model`.",
              "# proba = ...",
              "proba = model.predict_proba(Xn_te)[:, 1]",
              "import numpy as _np\n"
              "proba = _np.asarray(proba)\n"
              "assert proba.shape == yn_te.shape\n"
              "assert proba.min() >= 0 and proba.max() <= 1",
              "predict_proba returns a column per class, take index 1."),
            q("Make `acc`, `roc`, `pr`: accuracy (from `preds`), ROC-AUC and average precision (from `proba`), all vs `yn_te`.",
              "# acc, roc, pr = ...",
              "acc = accuracy_score(yn_te, preds)\nroc = roc_auc_score(yn_te, proba)\npr = average_precision_score(yn_te, proba)",
              "assert 0 <= acc <= 1\n"
              "assert 0.4 <= roc <= 1\n"
              "assert 0 <= pr <= 1\n"
              "assert roc > 0.5",
              "Threshold metrics use labels, ranking metrics use scores."),
            q("Make `cm`: the confusion matrix for `yn_te` vs `preds`.",
              "# cm = ...",
              "cm = confusion_matrix(yn_te, preds)",
              "assert cm.shape == (2, 2)\n"
              "assert int(cm.sum()) == len(yn_te)",
              "Rows are true classes, columns are predicted."),
         ]),
    # ---------------------------------------------------------------- Day 7 --
    dict(num=7, slug="eda_routine", title="EDA as a repeatable routine",
         topic="shapes, dtypes, missingness, balance, cardinality, leakage suspects",
         builders=[BUILD_PANDAS, BUILD_MODEL], extra="",
         spaced=[SR["sklearn_fit_proba"], SR["pandas_rate_by_device"]],
         today=[
            q("Make `shape` (of `mdf`) and `n_str` (how many columns of `mdf` are non-numeric, that is string columns).",
              "# shape = ...\n# n_str = ...",
              "shape = mdf.shape\nn_str = mdf.select_dtypes(exclude='number').shape[1]",
              "assert shape == (200, 7)\n"
              "assert int(n_str) == 3",
              "select_dtypes(exclude='number') isolates the string columns: user_id, device, genre."),
            q("Make `miss`: fraction missing per column of `mdf`, sorted high to low.",
              "# miss = ...",
              "miss = mdf.isna().mean().sort_values(ascending=False)",
              "assert miss.iloc[0] > 0\n"
              "assert miss['device'] > 0 and miss['runtime'] > 0\n"
              "assert miss['completed'] == 0",
              "Sort the missing fractions to see the worst columns first."),
            q("Make `balance`: the normalized class balance of `mdf['completed']`.",
              "# balance = ...",
              "balance = mdf['completed'].value_counts(normalize=True)",
              "assert abs(balance.sum() - 1.0) < 1e-9\n"
              "assert len(balance) == 2\n"
              "assert balance.min() < 0.5",
              "value_counts(normalize=True) shows the positive share."),
            q("Make `leaks`: a Python list of `mdf` columns that are leaks or non-features (measured after the outcome, or an id). Include the post-outcome one.",
              "# leaks = ...",
              "leaks = ['watch_frac', 'user_id']",
              "assert isinstance(leaks, list)\n"
              "assert 'watch_frac' in leaks",
              "watch_frac is set from the label, so it cannot exist at prediction time."),
            q("Make `card`: the number of unique `user_id` values in `mdf`.",
              "# card = ...",
              "card = mdf['user_id'].nunique()",
              "assert card == 40",
              "nunique() counts distinct values, a high count flags an id column."),
         ]),
    # ---------------------------------------------------------------- Day 8 --
    dict(num=8, slug="pipeline", title="Pipeline and ColumnTransformer",
         topic="ColumnTransformer, Pipeline, leakage-safe preprocessing",
         builders=[BUILD_NUMPY, BUILD_PANDAS, BUILD_MODEL], extra="",
         spaced=[SR["eda_balance"], SR["pandas_map"], SR["numpy_standardize"]],
         today=[
            q("Build `pre`: a ColumnTransformer that median-imputes and standard-scales `NUM_COLS`, and most-frequent-imputes and one-hot-encodes (handle_unknown='ignore') `CAT_COLS`.",
              "# pre = ...",
              "pre = ColumnTransformer([\n"
              "    ('num', Pipeline([('i', SimpleImputer(strategy='median')), ('s', StandardScaler())]), NUM_COLS),\n"
              "    ('cat', Pipeline([('i', SimpleImputer(strategy='most_frequent')), ('o', OneHotEncoder(handle_unknown='ignore'))]), CAT_COLS),\n"
              "])",
              "from sklearn.compose import ColumnTransformer as _CT\n"
              "assert isinstance(pre, _CT)\n"
              "_out = pre.fit(Xtr).transform(Xte)\n"
              "assert _out.shape[0] == len(Xte)\n"
              "assert _out.shape[1] > len(NUM_COLS)",
              "ColumnTransformer sends each column group to its own steps."),
            q("Build `pipe`: a Pipeline of your `pre` then LogisticRegression(max_iter=1000, class_weight='balanced'). Fit it on (`Xtr`, `ytr`).",
              "# pipe = ...",
              "pipe = Pipeline([('pre', pre), ('clf', LogisticRegression(max_iter=1000, class_weight='balanced'))]).fit(Xtr, ytr)",
              "from sklearn.pipeline import Pipeline as _P\n"
              "assert isinstance(pipe, _P)\n"
              "assert hasattr(pipe, 'predict')\n"
              "assert pipe.predict(Xte).shape == yte.shape",
              "A Pipeline chains preprocessing and the model as one estimator."),
            q("Make `n_features_out`: the number of columns `pre` produces after fitting on `Xtr`.",
              "# n_features_out = ...",
              "n_features_out = pre.fit(Xtr).transform(Xtr).shape[1]",
              "_w = pre.fit(Xtr).transform(Xtr).shape[1]\n"
              "assert n_features_out == _w",
              "Numeric columns stay, each categorical becomes its one-hot width."),
            q("Make `reason`: the single word completing 'a Pipeline avoids preprocessing leakage because the imputer and scaler are fit on the ___ split only'.",
              "# reason = ...",
              "reason = 'train'",
              "assert reason.strip().lower() == 'train'",
              "Inside cross-validation the Pipeline refits on each train fold."),
            q("Make `test_preds`: `pipe` predictions on `Xte`.",
              "# test_preds = ...",
              "test_preds = pipe.predict(Xte)",
              "import numpy as _np\n"
              "assert _np.asarray(test_preds).shape == yte.shape\n"
              "assert set(_np.asarray(test_preds).tolist()) <= {0, 1}",
              "The fitted Pipeline transforms then predicts in one call."),
         ]),
    # ---------------------------------------------------------------- Day 9 --
    dict(num=9, slug="cross_validation", title="Cross-validation and model comparison",
         topic="StratifiedKFold, cross_val_score, scoring choice, comparing to a baseline",
         builders=[BUILD_NUMPY, BUILD_PANDAS, BUILD_MODEL], extra=PIPE_EXTRA,
         spaced=[SR["pipeline_pre"], SR["sklearn_accuracy"], SR["numpy_argsort"]],
         today=[
            q("Make `cv`: a StratifiedKFold with 5 splits, shuffle=True, random_state=0.",
              "# cv = ...",
              "cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)",
              "from sklearn.model_selection import StratifiedKFold as _SKF\n"
              "assert isinstance(cv, _SKF)\n"
              "assert cv.get_n_splits() == 5",
              "Stratified folds keep the class balance in every fold."),
            q("Make `scores`: 5-fold cross_val_score of `pipe` on (`X`, `y`) using `cv` and scoring='average_precision'.",
              "# scores = ...",
              "scores = cross_val_score(pipe, X, y, cv=cv, scoring='average_precision')",
              "import numpy as _np\n"
              "scores = _np.asarray(scores)\n"
              "assert scores.shape == (5,)\n"
              "assert scores.min() >= 0 and scores.max() <= 1",
              "cross_val_score refits the whole pipe per fold."),
            q("Make `mean_s`, `std_s`: the mean and standard deviation of `scores`.",
              "# mean_s, std_s = ...",
              "mean_s, std_s = scores.mean(), scores.std()",
              "assert 0 <= mean_s <= 1 and std_s >= 0\n"
              "assert abs(mean_s - scores.mean()) < 1e-9",
              "Report mean and spread, never a single lucky split."),
            q("Make `metric`: the scoring string for an imbalanced binary target where ranking the positives matters.",
              "# metric = ...",
              "metric = 'average_precision'",
              "assert metric in {'average_precision', 'roc_auc'}",
              "PR-AUC (average_precision) suits rare positives."),
            q("Make `dummy_scores` (same cv and scoring, DummyClassifier most_frequent on (`X`,`y`)) and `beats` (True if `pipe` mean beats the dummy mean).",
              "# dummy_scores = ...\n# beats = ...",
              "dummy_scores = cross_val_score(DummyClassifier(strategy='most_frequent'), X, y, cv=cv, scoring='average_precision')\n"
              "beats = scores.mean() > dummy_scores.mean()",
              "import numpy as _np\n"
              "assert _np.asarray(dummy_scores).shape == (5,)\n"
              "assert beats is True or beats == True",
              "A model earns its place only by beating the trivial baseline."),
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
            q("Make `D`: the (2,3) Euclidean distance matrix between `PTS_A` and `PTS_B`, no loop.",
              "# D = ...",
              "D = np.sqrt(((PTS_A[:, None, :] - PTS_B[None, :, :]) ** 2).sum(axis=2))",
              "assert D.shape == (2, 3) and abs(D[1, 1] - np.sqrt(2)) < 1e-9",
              "New axes make the subtraction broadcast."),
            q("Make `rate_by_device`: completion rate per `device` in `df`, sorted high to low.",
              "# rate_by_device = ...",
              "rate_by_device = df.groupby('device')['completed'].mean().sort_values(ascending=False)",
              "assert abs(rate_by_device['tv'] - 0.75) < 1e-9",
              "groupby, mean the target, sort."),
            q("Make `clean`: a copy of `df` with `buffering` median-filled and `runtime` clipped to max 150.",
              "# clean = ...",
              "clean = df.assign(buffering=df['buffering'].fillna(df['buffering'].median()), runtime=df['runtime'].clip(upper=150))",
              "assert clean['buffering'].isna().sum() == 0 and clean['runtime'].max() <= 150",
              "fillna then clip, on a copy."),
            q("Make `merged`: `df` left-joined with `tier` on `genre`.",
              "# merged = ...",
              "merged = df.merge(tier, on='genre', how='left')",
              "assert len(merged) == 10 and 'tier' in merged.columns",
              "Left merge keeps every left row."),
            q("Make a stratified 80/20 split of `Xn`, `y` (random_state=0). Assign to `a_tr, a_te, b_tr, b_te`.",
              "# a_tr, a_te, b_tr, b_te = ...",
              "a_tr, a_te, b_tr, b_te = train_test_split(Xn, y, test_size=0.20, stratify=y, random_state=0)",
              "assert len(a_tr) == 160 and len(a_te) == 40",
              "stratify preserves the balance."),
            q("Make `leaks`: a list of `mdf` columns that cannot be used as features. Include the post-outcome one.",
              "# leaks = ...",
              "leaks = ['watch_frac', 'user_id']",
              "assert isinstance(leaks, list) and 'watch_frac' in leaks",
              "watch_frac is derived from the label."),
            q("Build `pre2`: the leakage-safe ColumnTransformer (median+scale `NUM_COLS`, most_frequent+one-hot `CAT_COLS`, handle_unknown='ignore').",
              "# pre2 = ...",
              "pre2 = ColumnTransformer([\n"
              "    ('num', Pipeline([('i', SimpleImputer(strategy='median')), ('s', StandardScaler())]), NUM_COLS),\n"
              "    ('cat', Pipeline([('i', SimpleImputer(strategy='most_frequent')), ('o', OneHotEncoder(handle_unknown='ignore'))]), CAT_COLS),\n"
              "])",
              "from sklearn.compose import ColumnTransformer as _CT\n"
              "assert isinstance(pre2, _CT)\n"
              "assert pre2.fit(Xtr).transform(Xte).shape[0] == len(Xte)",
              "Preprocessing inside the transformer fits on train folds only."),
            q("Make `result`: a dict with 'mean_ap' (5-fold mean average_precision of `pipe` on (`X`,`y`)) and 'beats_dummy' (True if it beats a most_frequent dummy).",
              "# result = ...",
              "cv2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)\n"
              "_s = cross_val_score(pipe, X, y, cv=cv2, scoring='average_precision')\n"
              "_d = cross_val_score(DummyClassifier(strategy='most_frequent'), X, y, cv=cv2, scoring='average_precision')\n"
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
        print(f"Day {day['num']:>2} verified: {count} questions  ->  {base}.ipynb")
    print(f"all quizzes verified ({total} questions across {len(DAYS)} days)")


if __name__ == "__main__":
    main()
