# Tubi ML Coding, loop 2, prep plan

**Format:** 60 min, CoderPad, Python with NumPy, Pandas, scikit-learn.
AI assistance allowed and graded. You are handed a dataset and build a working
ML solution, and you critique and improve a baseline.

**Target:** stage-1 rounds in the week of Mon Feb 1, 2027. Active plan finishes
Fri Jan 23, with Jan 25 to 31 as buffer. See `SCHEDULE.md` for the dated calendar
that maps each Day N below to a real date.
**Daily budget:** 60 to 120 focused minutes.

**Starting assumption:** Python is rusty. The first phase rebuilds raw package
fluency **with AI turned off**, learning by worked example. You cannot debug,
validate or critique AI output you could not have written yourself. AI comes on
in Phase 4, once the fundamentals are muscle memory.

---

## What this round actually tests

Map every practice session to the six graded criteria. If a drill does not move
one of these, drop it.

| Criterion | What a strong candidate does | Where it is built |
|---|---|---|
| Understand and analyze data | Reads a new DataFrame in 10 min: shapes, types, missingness, target balance, leakage suspects. | Phase 2, EDA checklist |
| Build a working solution | End-to-end pipeline that runs and produces a scored model, fast. | Phase 2 and 3 |
| Use AI as an accelerator | Drives the AI, verifies every line, integrates only what they understand. | Phase 4, AI playbook |
| Debug and validate results | Right metric, honest cross-validation, hunts for leakage, sanity-checks numbers. | Phase 3 |
| Explain design and tradeoffs | Narrates why this model, this metric, this split, and the alternatives. | all phases |
| Critique and improve a baseline | Spots leakage, wrong metric, no CV in someone else's code, then fixes it. | Phase 3, baseline drill |

The explicit message from the brief: execution and judgment beat sophistication.
A clean logistic-regression baseline with honest validation outscores a fancy
model with a leak.

---

## Staff-level habits for this format

Re-read before every mock.

1. **EDA before modeling, always.** First 10 minutes on a new dataset go to
   understanding it, not fitting. Shapes, dtypes, missingness, target balance,
   obvious leaks. Narrate what you see.
2. **Baseline first, then improve.** Simplest reasonable model that runs
   end-to-end (often logistic regression or a small tree) before anything clever.
   A running baseline is the floor you improve from and the thing you compare to.
3. **Split before you touch the data.** Train/test (or CV folds) first. Fit every
   transform on train only. Say "I split first to avoid leakage" out loud.
4. **Pick the metric on purpose.** Imbalanced classification is not accuracy.
   State the metric and why before you report a number.
5. **Validate like you mean it.** Cross-validation over a single split.
   Report mean and spread, not one lucky number.
6. **Hunt leakage actively.** Any feature that would not exist at prediction time,
   any transform fit on test, any target-derived column. Name the suspect.
7. **Use `Pipeline` and `ColumnTransformer`.** They make leakage structurally hard
   and read as production maturity.
8. **Sanity-check every number.** "98% accuracy on a 25% positive class, after a
   single split, with a feature called `watch_time`? That is a leak, not a model."
9. **Narrate tradeoffs continuously.** Model choice, metric choice, split choice,
   feature choice. One sentence each is enough.
10. **Drive the AI, do not follow it.** You decide the approach; AI types the parts
    you already know how to write. Read and verify everything before you run it.

---

## Phase 1 — Package fluency, NO AI (Days 1 to 6)

Goal: rebuild raw fluency so NumPy, Pandas and scikit-learn idioms come from the
fingers without lookups. **AI is off for this entire phase.** Work the
`fundamentals/` files: read the worked example, run it, then retype each idiom
from a blank file until it is reflexive.

Run files with:
`uv run --with numpy --with pandas --with scikit-learn python fundamentals/<file>.py`

### Day 1 — NumPy I: arrays, dtypes, indexing, broadcasting
- [ ] Work `fundamentals/numpy_by_example.py` sections 1 to 4.
- [ ] Idioms to own: `np.array`, `dtype`, `reshape`, boolean masks, fancy
  indexing, `axis=0` vs `axis=1`, broadcasting rules.
- [ ] Self-test: from a blank file, make a 100x3 random matrix, standardize each
  column (subtract mean, divide by std) using broadcasting, in under 5 min.

### Day 2 — NumPy II: reductions, vectorization, random
- [ ] Work `numpy_by_example.py` sections 5 to 7.
- [ ] Idioms: `sum/mean/std` with `axis`, `argmax/argsort`, `np.where`,
  `np.unique(return_counts=True)`, `rng = np.random.default_rng(seed)`.
- [ ] Rewrite one Python `for` loop as a vectorized expression. Feel the speedup.
- [ ] Self-test: compute pairwise Euclidean distances between two sets of points
  with broadcasting, no loops, in under 8 min.

### Day 3 — Pandas I: load, inspect, select, filter
- [ ] Work `fundamentals/pandas_by_example.py` sections 1 to 4.
- [ ] Idioms: `read_csv`, `head/info/describe/shape/dtypes`, `isna().sum()`,
  `value_counts(normalize=True, dropna=False)`, `.loc`/`.iloc`, boolean filtering.
- [ ] Self-test: on `datasets/make_dataset.py` output, print row count, dtypes,
  per-column missing fraction and target balance, in under 6 min.

### Day 4 — Pandas II: groupby, aggregation, transform
- [ ] Work `pandas_by_example.py` sections 5 to 7.
- [ ] Idioms: `groupby().agg(...)`, `groupby().size()`, named aggregation,
  `merge`, `assign`, `map`, handling `NaN` in groupby.
- [ ] Self-test: compute completion rate per device and per genre from the
  synthetic data, sorted, in under 8 min.

### Day 5 — Pandas III: dates, categoricals, cleaning
- [ ] Work `pandas_by_example.py` sections 8 to 10.
- [ ] Idioms: `pd.to_datetime`, `.dt` accessor, `astype("category")`, `fillna`,
  `drop_duplicates`, `clip`, detecting and handling outliers.
- [ ] Self-test: from the raw synthetic frame, produce a clean modeling frame
  (dedupe, parse dates, flag outliers, impute) and say what each step risks.

### Day 6 — scikit-learn I: estimator API, split, metrics
- [ ] Work `fundamentals/sklearn_by_example.py` sections 1 to 4.
- [ ] Idioms: `train_test_split(stratify=...)`, `fit/predict/predict_proba`,
  `LogisticRegression`, `accuracy/precision/recall/f1/roc_auc/average_precision`,
  `confusion_matrix`, `classification_report`.
- [ ] Self-test: fit logistic regression on the clean frame, report ROC-AUC and
  PR-AUC with a stratified split, in under 12 min.

---

## Phase 2 — End-to-end pipeline, still no AI (Days 7 to 10)

Goal: build a full, honest pipeline on a real-ish dataset by hand, so the shape
of a correct solution is automatic. AI stays off so the structure is yours.

### Day 7 — EDA as a repeatable routine
- [ ] Generate the data: `python datasets/make_dataset.py` writes `sessions.csv`.
- [ ] Run the EDA checklist in `CODING_PLAYBOOK.md` top to bottom. Write findings
  as comments: missingness, imbalance, dtype issues, three leakage suspects.
- [ ] Self-test: in under 10 min, produce a written data summary a teammate could
  act on, and name the target and the task type.

### Day 8 — `Pipeline` and `ColumnTransformer`
- [ ] Work `sklearn_by_example.py` sections 5 to 6.
- [ ] Build a preprocessing + model `Pipeline`: `ColumnTransformer` with
  `SimpleImputer` + `OneHotEncoder` for categoricals, `SimpleImputer` +
  `StandardScaler` for numerics, into `LogisticRegression`.
- [ ] Say out loud why the Pipeline prevents the "fit scaler on full data" leak.
- [ ] Self-test: rebuild the Pipeline from a blank file in under 15 min.

### Day 9 — Cross-validation and model comparison
- [ ] Work `sklearn_by_example.py` sections 7 to 8.
- [ ] Use `cross_val_score` / `cross_validate` with `StratifiedKFold`. Compare
  logistic regression vs `RandomForestClassifier` vs `HistGradientBoostingClassifier`
  on the right metric. Report mean and std.
- [ ] Self-test: which model wins, by how much, is the gap inside one std? Answer
  in two sentences with numbers.

### Day 10 — First full solo build (timed, 45 min, no AI)
- [ ] From the raw `sessions.csv`: EDA, clean, split, Pipeline, CV, pick a model,
  report the right metric, write three tradeoff sentences.
- [ ] This is the skeleton every mock reuses. If it runs end-to-end and the
  numbers are honest, Phase 2 is done.

---

## Phase 3 — Validation, debugging and baseline critique (Days 11 to 14)

Goal: the judgment layer. This is where the round is won or lost.

### Day 11 — Leakage, the deep version
- [ ] Study the leakage families: target leakage (post-outcome feature),
  preprocessing leakage (transform fit on test), temporal leakage (future rows in
  train), group leakage (same user in train and test).
- [ ] For the synthetic data, identify which family `watch_time_min` and
  `pct_watched` belong to and prove it by comparing CV score with and without them.
- [ ] Self-test: explain each family in one sentence with a Tubi example.

### Day 12 — Metrics and thresholds for imbalance
- [ ] Why accuracy lies on a 25% positive class. ROC-AUC vs PR-AUC and when each
  is the honest choice. Threshold selection vs the default 0.5.
- [ ] `class_weight="balanced"`, probability calibration (`CalibratedClassifierCV`),
  precision-recall tradeoff for a product decision.
- [ ] Self-test: pick a metric and a threshold for "auto-play next episode" and
  defend both.

### Day 13 — Baseline critique drill (centerpiece)
- [ ] Read and run `baselines/flawed_baseline.py`. It prints a great-looking
  number. Do NOT open the answers yet.
- [ ] Write a critique: list every flaw, rank by impact, say how you would fix each.
- [ ] Then open `baselines/flawed_baseline_ANSWERS.md` and score yourself. Target:
  find at least the leak, the single-split-no-CV issue and the wrong metric.
- [ ] Fix the baseline into an honest pipeline. Watch the "accuracy" collapse to
  the real number. That collapse is the whole point of this round.

### Day 14 — Debugging reflexes
- [ ] Drill the sanity-check reflex: any metric that looks too good, trace it to a
  leak before celebrating. Any metric at chance, check the split and the target.
- [ ] Shape and dtype debugging: `X.shape`, `y.value_counts`, `dtypes`, NaN after
  a transform, string columns reaching a numeric model.
- [ ] Self-test: given a pipeline that errors, read the traceback and fix it in
  under 5 min. Use `baselines/` variants or break your own Day 10 build on purpose.

---

## Phase 4 — AI as an accelerator (Days 15 to 17)

Goal: now turn AI on and practice using it the way the rubric rewards. Read
`AI_ASSIST_PLAYBOOK.md` first.

### Day 15 — The AI workflow
- [ ] Redo the Day 10 build, now AI-allowed, but drive it: you decide EDA, split,
  metric, model. Ask AI only for the parts you already know how to write, to go
  faster. Read and verify every line before running.
- [ ] Practice narrating: "I am asking the assistant to scaffold the
  ColumnTransformer because I know the shape I want; I will check it fits on train
  only."
- [ ] Self-test: time the AI-assisted build vs Day 10. Faster, and still fully yours.

### Day 16 — AI critique and verification drills
- [ ] Ask AI to write a baseline for `sessions.csv`. Then critique the AI's output
  the same way you critiqued `flawed_baseline.py`. AI leaks too.
- [ ] Practice catching a hallucinated sklearn argument and a subtle leak in
  AI-generated code. Verification is the graded skill, not generation.

### Day 17 — When AI is wrong or unavailable
- [ ] Do one full build with AI off again, timed. Proves the fundamentals held and
  you are not dependent.
- [ ] Practice the recovery line: "The assistant suggested X; that leaks because Y,
  so I will do Z instead." Catching AI is a strong signal.

---

## Phase 5 — Timed full mocks (Days 18 to 21)

Strict 60-min, think out loud, AI allowed, interviewer protocol
(see `../Memory/feedback_interview_roleplay.md`).

### Day 18 — Mock 1 (sealed): build from a dataset
- [ ] `mocks/MOCK_1_PROMPT.md`. Do not peek until the clock starts.
- [ ] 60 min: EDA, baseline, improve, validate, narrate tradeoffs.
- [ ] Retro: 5 bullets, what stalled, which habit you skipped.

### Day 19 — Mock 1 retro and fix the weakest phase
- [ ] Rebuild the one phase that stalled, under 15 min.

### Day 20 — Mock 2 (sealed): critique and improve a baseline
- [ ] Handed a flawed baseline plus the dataset. 60 min to critique, fix, validate,
  explain. This mirrors criterion 6 directly.

### Day 21 — Final polish and rest
- [ ] Light review of the playbook and the EDA + validation + critique checklists.
- [ ] Confirm CoderPad, camera, screen share. No new material.

---

## Interview-day flow (keep this visible)

- **Min 0 to 3:** clarify. Target? Task type? Metric that matters to the product?
  What does a row represent? What is available at prediction time?
- **Min 3 to 13:** EDA. Shapes, dtypes, missingness, balance, leakage suspects.
  Narrate.
- **Min 13 to 28:** baseline. Split first, Pipeline, simplest sound model, right
  metric, CV. Get an honest number.
- **Min 28 to 48:** improve. One change at a time, each validated against the
  baseline: features, model, threshold, class weights.
- **Min 48 to 60:** critique, tradeoffs, next steps. "At Tubi scale I would..."
  If handed a baseline, this is where the critique lives, so front-load it.

---

## Reference resources (by need, not cover-to-cover)

- scikit-learn user guide: Pipeline, ColumnTransformer, cross-validation, metrics.
- Pandas: 10 minutes to pandas, then the groupby and merge sections.
- NumPy: the absolute basics and broadcasting pages.
- The old loop-1 from-scratch drills (`../prep_days/`) are now breadth-round talking
  points, not coding tasks. Do not spend coding time there.

---

## Tracking notes (1 to 2 lines per day)

- Day 1:
- Day 2:
- ...
