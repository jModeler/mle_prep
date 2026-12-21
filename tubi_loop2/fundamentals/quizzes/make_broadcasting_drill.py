"""
Generate a standalone self-test notebook on broadcasting and pairwise distances.

Emits a blank template and a separate solutions notebook, same convention as the
daily quizzes. Self-verifies every check against its reference solution.

Run:
    uv run --with nbformat --with numpy python \
        tubi_loop2/fundamentals/quizzes/make_broadcasting_drill.py
"""

import io
import os
from contextlib import redirect_stdout

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

SEED = 0
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_PATH = os.path.join(HERE, "extra_broadcasting_distances.ipynb")
SOLUTIONS_PATH = os.path.join(HERE, "solutions", "extra_broadcasting_distances_solutions.ipynb")

PREAMBLE = (
    "# Preamble: run this first. Builds the seeded data for this drill.\n"
    "import numpy as np\n"
    "RNG = np.random.default_rng(0)\n"
    "A = np.array([[0., 0.], [1., 1.], [3., 0.]])           # (3,2): 3 points in 2D\n"
    "B = np.array([[0., 1.], [2., 2.], [0., 0.], [1., 0.]]) # (4,2): 4 points in 2D\n"
    "A3D = RNG.random((5, 3))                               # (5,3): 5 points in 3D\n"
    "B3D = RNG.random((6, 3))                               # (6,3): 6 points in 3D\n"
    "print('preamble loaded')\n"
)

INTRO = (
    "# Drill: broadcasting and pairwise distances\n\n"
    "Self-test on the mechanic behind the distance matrix: inserting axes with "
    "`None`, the broadcasting rule, and building an (M, N) distance matrix for any "
    "M, N and any dimension.\n\n"
    "How to use:\n"
    "1. Run the preamble cell once.\n"
    "2. For each question, write your answer in the empty cell, then run the check "
    "cell for PASS or FAIL.\n"
    "3. Open the matching notebook in `solutions/` only after you attempt.\n\n"
    "The data uses 3 points in A and 4 in B on purpose, so nothing is hard-coded to "
    "the 2-by-3 example."
)


def check_block(body_lines):
    """Wrap assert lines in a PASS/FAIL printer, matching the daily quizzes."""
    inner = "\n".join("    " + line for line in body_lines)
    return (
        "# Grade your answer: run this cell.\n"
        "try:\n"
        f"{inner}\n"
        '    print("PASS")\n'
        "except Exception as _e:\n"
        '    print("FAIL:", repr(_e))\n'
    )


QUESTIONS = [
    dict(
        prompt="**Q1.** Without running it, predict the shape of `A[None, :, :]`. "
               "Assign your prediction as a tuple to `guess` (for example `guess = (1, 2, 3)`).",
        stub="# guess = (..., ..., ...)\n",
        solution="guess = (1, 3, 2)",
        check=["assert guess == A[None, :, :].shape"],
        note="A is (3, 2). `None` at the front inserts a new length-1 first axis, giving (1, 3, 2).",
    ),
    dict(
        prompt="**Q2.** Insert axes so A sits on axis 0 and B on axis 1. Make `A3` with "
               "shape (3, 1, 2) and `B3` with shape (1, 4, 2), using `None`. Keep the values.",
        stub="# A3 = ...\n# B3 = ...\n",
        solution="A3 = A[:, None, :]\nB3 = B[None, :, :]",
        check=[
            "assert A3.shape == (3, 1, 2) and B3.shape == (1, 4, 2)",
            "assert np.array_equal(A3[:, 0, :], A)",
            "assert np.array_equal(B3[0, :, :], B)",
        ],
        note="`A[:, None, :]` keeps the points on axis 0 and adds a size-1 slot in the "
             "middle. `B[None, :, :]` adds the size-1 slot at the front.",
    ),
    dict(
        prompt="**Q3.** Build `diff`, the pairwise difference tensor of shape (3, 4, 2), "
               "where `diff[i, j] = A[i] - B[j]`, using broadcasting.",
        stub="# diff = ...\n",
        solution="diff = A[:, None, :] - B[None, :, :]",
        check=[
            "assert diff.shape == (3, 4, 2)",
            "_ref = np.array([[A[i] - B[j] for j in range(len(B))] for i in range(len(A))])",
            "assert np.allclose(diff, _ref)",
        ],
        note="The size-1 axes stretch: A's middle 1 becomes 4, B's leading 1 becomes 3.",
    ),
    dict(
        prompt="**Q4.** Build `D`, the (3, 4) Euclidean distance matrix where "
               "`D[i, j]` is the distance from `A[i]` to `B[j]`.",
        stub="# D = ...\n",
        solution="D = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))",
        check=[
            "assert D.shape == (3, 4)",
            "assert (D >= 0).all()",
            "_ref = np.array([[np.sqrt(((A[i] - B[j]) ** 2).sum()) for j in range(len(B))] for i in range(len(A))])",
            "assert np.allclose(D, _ref)",
        ],
        note="Square the (3,4,2) differences, sum over the coordinate axis (axis 2), then sqrt.",
    ),
    dict(
        prompt="**Q5.** Build `D2` by putting B on axis 0 and A on axis 1, so its shape is "
               "(4, 3). It should equal the transpose of `D` from Q4.",
        stub="# D2 = ...\n",
        solution="D2 = np.sqrt(((B[:, None, :] - A[None, :, :]) ** 2).sum(axis=2))",
        check=[
            "assert D2.shape == (4, 3)",
            "assert np.allclose(D2, D.T)",
        ],
        note="Whichever point set you put on axis 0 becomes the rows. Swapping them "
             "transposes the result; the distances are the same.",
    ),
    dict(
        prompt="**Q6.** Generalize to 3 dimensions. Build `D3`, the distance matrix between "
               "`A3D` (5 points) and `B3D` (6 points), shape (5, 6).",
        stub="# D3 = ...\n",
        solution="D3 = np.sqrt(((A3D[:, None, :] - B3D[None, :, :]) ** 2).sum(axis=2))",
        check=[
            "assert D3.shape == (5, 6)",
            "assert (D3 >= 0).all()",
            "_ref = np.array([[np.sqrt(((A3D[i] - B3D[j]) ** 2).sum()) for j in range(len(B3D))] for i in range(len(A3D))])",
            "assert np.allclose(D3, _ref)",
        ],
        note="Identical code. The coordinate axis is now length 3, so `sum(axis=2)` sums 3 terms.",
    ),
    dict(
        prompt="**Q7.** Build `S`, the pairwise distances of `A` to itself, shape (3, 3). "
               "It should be symmetric with a zero diagonal.",
        stub="# S = ...\n",
        solution="S = np.sqrt(((A[:, None, :] - A[None, :, :]) ** 2).sum(axis=2))",
        check=[
            "assert S.shape == (3, 3)",
            "assert np.allclose(S, S.T)",
            "assert np.allclose(np.diag(S), 0)",
        ],
        note="Comparing a set to itself gives a square, symmetric matrix with zeros on the diagonal.",
    ),
    dict(
        prompt="**Q8.** (stretch) Build `DSQ`, the (3, 4) SQUARED distances between A and B, "
               "without the 3D intermediate, using the identity "
               "`||a - b||^2 = ||a||^2 + ||b||^2 - 2 a . b`. It should match the squared "
               "Euclidean distances.",
        stub="# DSQ = ...\n",
        solution="DSQ = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T",
        check=[
            "assert DSQ.shape == (3, 4)",
            "_ref = np.array([[((A[i] - B[j]) ** 2).sum() for j in range(len(B))] for i in range(len(A))])",
            "assert np.allclose(DSQ, _ref, atol=1e-8)",
        ],
        note="This is a matrix multiply, so it avoids the (M, N, D) array. In practice clip "
             "tiny negative values from float error before sqrt.",
    ),
]


def build_template():
    nb = new_notebook()
    cells = [new_markdown_cell(INTRO), new_code_cell(PREAMBLE)]
    for q in QUESTIONS:
        cells.append(new_markdown_cell(q["prompt"]))
        cells.append(new_code_cell(q["stub"]))
        cells.append(new_code_cell(check_block(q["check"])))
    nb.cells = cells
    return nb


def build_solutions():
    nb = new_notebook()
    cells = [
        new_markdown_cell("# Solutions: broadcasting and pairwise distances"),
        new_code_cell(PREAMBLE),
    ]
    for q in QUESTIONS:
        cells.append(new_markdown_cell(q["prompt"]))
        cells.append(new_code_cell(q["solution"]))
        cells.append(new_markdown_cell("_" + q["note"] + "_"))
    nb.cells = cells
    return nb


def verify():
    ns = {}
    exec(compile(PREAMBLE, "<preamble>", "exec"), ns)
    for i, q in enumerate(QUESTIONS, 1):
        exec(compile(q["solution"], f"<q{i}-solution>", "exec"), ns)
        out = io.StringIO()
        with redirect_stdout(out):
            exec(compile(check_block(q["check"]), f"<q{i}-check>", "exec"), ns)
        result = out.getvalue()
        if "PASS" not in result or "FAIL" in result:
            raise AssertionError(f"Q{i} check did not pass: {result.strip()}")
    print(f"verified: {len(QUESTIONS)} questions")


if __name__ == "__main__":
    verify()
    os.makedirs(os.path.dirname(SOLUTIONS_PATH), exist_ok=True)
    for path, nb in [(TEMPLATE_PATH, build_template()), (SOLUTIONS_PATH, build_solutions())]:
        nbformat.validate(nb)
        with open(path, "w") as fh:
            nbformat.write(nb, fh)
        print("wrote", os.path.relpath(path, HERE))
    print("all checks passed")
