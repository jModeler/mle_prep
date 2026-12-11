# Fundamentals, no AI

This is the Phase 1 ramp: rebuild raw fluency in NumPy, Pandas and scikit-learn
so the idioms come from the fingers. **AI is off for this whole phase.** You
cannot validate or critique AI output you could not have written yourself, so
first you write it yourself.

## How to use each file

1. **Read** the worked examples top to bottom. Each is a runnable, printed demo.
2. **Run** it and read the output next to the code:
   ```
   uv run --with numpy --with pandas --with scikit-learn python fundamentals/numpy_by_example.py
   ```
3. **Retype from blank.** Close the file. In a new scratch file, reproduce each
   idiom from memory. Repeat until it is reflexive, no lookups.
4. **Do the "NOW YOU TRY" block** at the bottom of each file, timed, no AI.

## Order

1. `numpy_by_example.py` — arrays, indexing, broadcasting, reductions, vectorization.
2. `pandas_by_example.py` — load, inspect, select, filter, groupby, merge, dates,
   categoricals, cleaning.
3. `sklearn_by_example.py` — estimator API, split, metrics, Pipeline,
   ColumnTransformer, cross-validation, model comparison.

The sklearn file uses the synthetic dataset from `../datasets/make_dataset.py`, so
it also doubles as a first honest end-to-end build.

## The rule

If you reach for AI during this phase, stop. The point is to make the packages
muscle memory so that in Phase 4, when AI is on, you are the senior reviewing a
fast junior, not a passenger.
