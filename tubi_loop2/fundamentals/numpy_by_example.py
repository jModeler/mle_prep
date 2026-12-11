"""
NumPy by example (no AI).

Read, run, then retype each idiom from a blank file until reflexive.
    uv run --with numpy python fundamentals/numpy_by_example.py

Sections:
  1. arrays and dtypes
  2. reshape and indexing (basic, fancy, boolean)
  3. axis: 0 vs 1
  4. broadcasting
  5. reductions (sum, mean, std, argmax, argsort)
  6. vectorization (loop vs vectorized, where, unique)
  7. random with a seeded generator
"""

import numpy as np

SEED = 42


def section(title):
    print(f"\n{'=' * 4} {title} {'=' * 4}")


# 1. arrays and dtypes --------------------------------------------------------
section("1. arrays and dtypes")
a = np.array([1, 2, 3], dtype=np.float64)
print("array:", a, "| dtype:", a.dtype, "| shape:", a.shape, "| ndim:", a.ndim)
print("zeros:", np.zeros(3), "| ones:", np.ones(3), "| arange:", np.arange(0, 6, 2))
print("linspace:", np.linspace(0, 1, 5))
# dtype matters: integer arrays truncate.
print("int array // :", (np.array([3, 7]) / 2), "<- true division always floats")

# 2. reshape and indexing -----------------------------------------------------
section("2. reshape and indexing")
m = np.arange(12).reshape(3, 4)          # 3 rows, 4 cols
print("matrix:\n", m)
print("row 0:", m[0], "| col 1:", m[:, 1], "| element [1,2]:", m[1, 2])
print("slice rows 0-1, cols 1-3:\n", m[0:2, 1:3])
# fancy indexing: pick specific rows/cols by index arrays
print("rows [0,2]:\n", m[[0, 2]])
# boolean masking: the workhorse for filtering
mask = m % 2 == 0
print("even mask count:", mask.sum(), "| even values:", m[mask])
m2 = m.copy()
m2[m2 > 6] = 0                           # assign through a mask
print("after zeroing >6:\n", m2)

# 3. axis: 0 vs 1 -------------------------------------------------------------
section("3. axis 0 vs 1")
# axis=0 collapses rows (result has one value per column).
# axis=1 collapses columns (result has one value per row).
print("sum axis=0 (per column):", m.sum(axis=0))
print("sum axis=1 (per row):", m.sum(axis=1))
print("mean axis=0:", m.mean(axis=0))

# 4. broadcasting -------------------------------------------------------------
section("4. broadcasting")
# A (3,4) array minus a (4,) row vector subtracts the row from every row.
col_means = m.mean(axis=0)               # shape (4,)
centered = m - col_means                 # broadcast (4,) across 3 rows
print("column-centered:\n", centered)
# standardize each column: (x - mean) / std, all by broadcasting, no loops
std = m.std(axis=0)
standardized = (m - col_means) / std
print("standardized col means (~0):", standardized.mean(axis=0).round(6))
# column vector (3,1) broadcasts the other way
col = np.array([[10], [20], [30]])
print("add column vector:\n", m + col)

# 5. reductions ---------------------------------------------------------------
section("5. reductions")
v = np.array([3.0, 1.0, 4.0, 1.0, 5.0])
print("sum:", v.sum(), "mean:", v.mean(), "std:", v.std().round(3), "max:", v.max())
print("argmax (index of max):", v.argmax())
print("argsort (indices that sort):", v.argsort())
print("top-2 values via argsort:", v[v.argsort()[::-1][:2]])

# 6. vectorization ------------------------------------------------------------
section("6. vectorization")
x = np.arange(1, 6)
# loop version (slow, verbose)
loop = []
for val in x:
    loop.append(val ** 2 if val % 2 == 0 else val)
# vectorized version (fast, one line)
vec = np.where(x % 2 == 0, x ** 2, x)
print("loop:", loop, "| vectorized:", vec)
# np.unique with counts: the value_counts of numpy
vals, counts = np.unique(np.array([1, 1, 2, 3, 3, 3]), return_counts=True)
print("unique:", vals, "| counts:", counts)
# pairwise squared distances between two point sets, no loops (broadcasting)
pts_a = np.array([[0.0, 0.0], [1.0, 1.0]])       # (2, 2)
pts_b = np.array([[0.0, 1.0], [2.0, 2.0], [0.0, 0.0]])  # (3, 2)
diff = pts_a[:, None, :] - pts_b[None, :, :]     # (2, 3, 2)
dists = np.sqrt((diff ** 2).sum(axis=2))         # (2, 3)
print("pairwise distances (2x3):\n", dists.round(3))

# 7. random with a seeded generator ------------------------------------------
section("7. seeded random")
rng = np.random.default_rng(SEED)        # prefer this over np.random.seed
print("uniform:", rng.random(3).round(3))
print("normal:", rng.normal(0, 1, 3).round(3))
print("integers:", rng.integers(0, 10, 5))
print("choice:", rng.choice(["a", "b", "c"], size=4, p=[0.6, 0.3, 0.1]))

print("\nall sections ran.")

# ---------------------------------------------------------------------------
# NOW YOU TRY (no AI, from a blank file, timed)
# ---------------------------------------------------------------------------
# 1. Make a 100x3 matrix of random normals. Standardize each column with
#    broadcasting (subtract column mean, divide by column std). Verify the
#    resulting column means are ~0 and stds ~1.  Target 5 min.
# 2. Given two arrays of 2D points (shapes (m,2) and (n,2)), compute the full
#    (m,n) Euclidean distance matrix with no Python loops.  Target 8 min.
# 3. Given a 1D score array, return the indices of the top-5 scores, highest
#    first, using argsort.  Target 3 min.
