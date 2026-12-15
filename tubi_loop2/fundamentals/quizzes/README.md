# Daily quiz notebooks (spaced repetition)

Active-recall self-tests for the package-fluency days, Day 1 to Day 10. One quiz
per day, with the answers in a separate `solutions/` notebook so the attempt
stays a real test.

Three folders, three roles:
- `day_NN_<topic>.ipynb` : the blank template. It stays empty so you can re-drill it.
- `attempts/day_NN_<topic>.ipynb` : your completed copy, committed so your work is kept.
- `solutions/day_NN_<topic>_solutions.ipynb` : the reference answers.

When you finish a day, save your worked notebook into `attempts/` (see
`attempts/README.md`). Do not fill in the template; keep it blank for the next pass.

## How a quiz works

Each `day_NN_<topic>.ipynb` has:
1. A preamble cell. Run it once; it builds the seeded data for that day.
2. A "Spaced recall" section (from Day 2 on): 3 to 4 quick questions from earlier
   days, then a "Today" section of about 10 to 12 new questions (Day 10 is a larger
   cumulative capstone).
3. Per question: a prompt, an empty cell where you write your answer, and a check
   cell that prints PASS or FAIL.

The check validates by property or by a known value. It does not show the method,
so you have to recall it. Selection questions assert the exact length and sorted
contents, so a replace-style or wrong-length answer cannot slip through. Open the
matching `solutions/day_NN_<topic>_solutions.ipynb` only after you attempt.

## The daily routine (about 10 minutes)

1. Open today's quiz. Run the preamble.
2. Do the Spaced recall block first, from memory. These are the retention reps.
3. Do the Today block.
4. For any FAIL, open the solution, read the idiom, then redo the question from a
   blank cell until it passes.

## Why spaced recall (the Anki idea)

Retention comes from recalling a fact again just as you are about to forget it, at
growing gaps. Each quiz reviews earlier days on a 1/3/7-day cadence: Day N re-tests
Day N-1, Day N-3 and Day N-7 where those exist. Day 10 is a cumulative capstone
that samples all of Days 1 to 9 plus one small end-to-end build.

## Running the notebooks

No packages are installed on system Python here, so launch Jupyter through uv:

```
uv run --with jupyter --with numpy --with pandas --with scikit-learn jupyter lab
```

VS Code also opens `.ipynb` files directly; pick a kernel that has numpy, pandas
and scikit-learn.

## Regenerating

The notebooks are built by `make_quizzes.py`, which also self-verifies that every
check passes against its reference solution before writing. It writes only the
templates and `solutions/`, so your `attempts/` are safe across regeneration. To
change or add questions, edit the question bank in that file and rerun:

```
uv run --with nbformat --with numpy --with pandas --with scikit-learn \
    python tubi_loop2/fundamentals/quizzes/make_quizzes.py
```
