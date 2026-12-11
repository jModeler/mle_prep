# Flawed baseline, the answer key

Do not read this until you have run `flawed_baseline.py`, written your own
critique, and ranked the flaws by impact. Then score yourself.

**Target to hit:** find the leak, the single-split-no-CV, and the wrong metric on
your own. Those three are the ones that change the conclusion.

---

## The headline is a lie

The baseline prints **accuracy 0.991**. The honest number, same data, same model
family, done right, is **accuracy 0.695, ROC-AUC 0.772, PR-AUC 0.516** under
5-fold stratified cross-validation, with a positive base rate of 0.242.

The whole exercise is explaining why 0.991 is not real and what 0.695 means.

---

## Flaws, ranked by impact

### 1. Target leakage (highest impact)
`X = numeric.drop(columns=["session_id"])` keeps every numeric column, including
`pct_watched` and `watch_time_min`. Both are measured after the session ends. The
target is literally `pct_watched >= 0.90`. The model is reading the answer.

Proof: keep the leaks but do everything else right (stratified 5-fold CV, Pipeline,
no preprocessing leak) and you still get **PR-AUC 0.998**. So the inflation is the
leak itself, not just the sloppy split. That is the tell of target leakage: fixing
the process does not fix the number, only dropping the feature does.

Fix: drop any post-outcome feature. Ask for each column, "does this exist at
prediction time?" If no, it is out.

### 2. Preprocessing leakage
`StandardScaler().fit_transform(X)` runs on the full X before `train_test_split`.
The scaler sees test statistics. Here the effect is small, but the habit is the
bug. In the real round the interviewer will flag it instantly.

Fix: put the scaler inside a `Pipeline` and let CV fit it on each train fold only.

### 3. Wrong metric
Accuracy on a 24% positive class. A model that always predicts "not completed"
scores 0.758 accuracy while being useless. Note the honest balanced model scores
**0.695 accuracy, below that trivial 0.758**, because `class_weight="balanced"`
trades accuracy for recall on the minority. That is exactly why accuracy is the
wrong lens.

Fix: report ROC-AUC and PR-AUC, plus precision and recall at a chosen threshold.
PR-AUC 0.516 against a 0.242 base rate shows real lift; a random model sits near
0.242.

### 4. No cross-validation
One `train_test_split`, one number. No sense of variance.

Fix: `StratifiedKFold(n_splits=5)`, report mean and std.

### 5. No stratification and no seed
`train_test_split(..., test_size=0.2)` without `stratify=y` or `random_state`. The
test set can drift from the true balance, and the result is not reproducible.

Fix: `stratify=y, random_state=42`.

### 6. Duplicate rows straddle the split
The data has ~3% fully duplicated sessions (never `drop_duplicates`). The same row
can land in both train and test, inflating the score.

Fix: `drop_duplicates()` before splitting.

### 7. Group leakage on user_id
Even after dedup, the same `user_id` appears in train and test. If the goal is to
generalize to new users, this leaks user-specific signal.

Fix: `GroupKFold` on `user_id` when user-generalization is the goal. Decide which
generalization you want and split accordingly.

### 8. dropna throws away data and biases the sample
`X.notna().all(axis=1)` drops every row with any missing value (device, genre,
buffering). That is a biased subsample and discards signal.

Fix: impute (median for numerics, most-frequent for categoricals) inside the
Pipeline, and add a missing-indicator when missingness is informative.

### 9. Categorical signal thrown away
`select_dtypes(include=[np.number])` silently drops `device`, `content_type` and
`genre`, which carry real signal. The baseline never encodes them.

Fix: `OneHotEncoder(handle_unknown="ignore")` for categoricals in a
`ColumnTransformer`.

### 10. Outliers not handled
`title_runtime_min` has junk 99999 values that distort the scaler.

Fix: clip or winsorize, or use a robust scaler.

### 11. Default 0.5 threshold on an imbalanced target
`model.predict()` uses 0.5. On rare positives the operating threshold should match
the product decision.

Fix: choose the threshold from the precision-recall curve for the actual use (for
example higher recall for "surface this title," higher precision for "auto-play").

### 12. No trivial baseline to compare against
Never checks `DummyClassifier(strategy="most_frequent")`. Without it you cannot say
whether 0.991 (or 0.695) is good.

Fix: always report the majority-class and random baselines alongside the model.

---

## The honest rebuild

Use the leakage-safe recipe in `../CODING_PLAYBOOK.md`:

1. `drop_duplicates()`, drop the leaky columns, clip the runtime outliers.
2. `train_test_split(stratify=y, random_state=42)`, or go straight to CV.
3. `ColumnTransformer` + `Pipeline`: median-impute + scale numerics,
   most-frequent-impute + one-hot categoricals, into `LogisticRegression(
   class_weight="balanced")`.
4. `StratifiedKFold(5)` with `cross_validate` on `average_precision` and `roc_auc`.
   Use `GroupKFold` on `user_id` if the goal is new-user generalization.
5. Compare to `DummyClassifier`. Tune the threshold for the product decision.

Expected honest result: accuracy ~0.70, ROC-AUC ~0.77, PR-AUC ~0.52. The drop from
0.991 is the point. Say it plainly: "the baseline was reading the outcome; the real
model has moderate signal, and here is the metric that shows it."

---

## What to say to the interviewer (90 seconds)

"The 0.991 is not real. The baseline keeps `pct_watched` and `watch_time_min`,
which are measured after the session ends, so the model is reading the label. It
also fits the scaler before the split, uses accuracy on a 24% positive class, and
reports a single split with duplicates in it. I would drop the post-outcome
features, move preprocessing into a Pipeline, cross-validate with stratified folds,
and report PR-AUC with a tuned threshold. I expect the honest number to fall to
around 0.70 accuracy and a PR-AUC near 0.52 against a 0.24 base rate, which is
moderate but real signal. That is the number I would make a decision on."
