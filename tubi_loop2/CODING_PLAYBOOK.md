# ML Coding round, the 60-minute playbook

Re-read before every mock and on interview morning. Four checklists: the minute
plan, EDA, validation, and baseline critique. Keep these mechanical so your head
is free for judgment and narration.

---

## The minute plan

| Window | Phase | What you do |
|---|---|---|
| 0 to 3 | Clarify | Target, task type, product metric, what a row is, what is known at prediction time. |
| 3 to 13 | EDA | Run the EDA checklist. Narrate findings and name leakage suspects. |
| 13 to 28 | Baseline | Split first, Pipeline, simplest sound model, right metric, CV. Honest number. |
| 28 to 48 | Improve | One change at a time, each validated against the baseline. |
| 48 to 60 | Critique and wrap | Tradeoffs, limitations, next steps, scale. If handed a baseline, front-load this. |

If you fall behind, protect the baseline. A running baseline with honest
validation beats a half-built fancy model. "Working first, polish second."

---

## Clarifying questions worth asking (pick 3 to 4)

- What are we predicting, and is it classification or regression?
- Which metric matters for the product decision this feeds?
- What does one row represent? One session, one user, one title?
- Which columns are known at prediction time vs recorded after the outcome?
- How fresh does this need to be, batch or real-time? (Signals time-based split.)
- Is there a user or group key that must not straddle train and test?

Asking about prediction-time availability and group keys signals leakage
awareness before you have written a line. That is a staff tell.

---

## EDA checklist (first 10 minutes on any dataset)

Run these and say what each tells you. Do not model yet.

```python
df.shape                                  # rows, cols. Is this big or small?
df.head()                                 # what does a row look like?
df.info()                                 # dtypes. Strings that should be numbers?
df.describe(include="all")                # ranges, obvious outliers, cardinality
df.isna().mean().sort_values()            # missing fraction per column
df.duplicated().sum()                     # duplicate rows -> train/test contamination
y.value_counts(normalize=True)            # class balance -> metric choice
df.nunique().sort_values()                # high-cardinality cats, constant columns
# For each candidate feature: could this exist BEFORE the outcome? If no -> leak.
```

Write the answers as comments. By minute 13 you should be able to say: the task,
the target, the metric, the top missingness, the balance, and three leakage
suspects.

**Leakage suspects to always check:** any column whose name echoes the target,
any post-event measurement (watch time, revenue, duration), any id with as many
unique values as rows, anything that is suspiciously predictive in a quick
correlation.

---

## Baseline recipe (sklearn, leakage-safe)

```python
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

# 1. Split FIRST. Stratify for classification. Fixed seed.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 2. Preprocess inside a ColumnTransformer so transforms fit on train only.
num = ["title_runtime_min", "user_tenure_days", "prev_completions", "buffering_events"]
cat = ["device", "content_type", "genre"]
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
])

# 3. Simplest sound model as the baseline.
clf = Pipeline([("pre", pre),
                ("lr", LogisticRegression(max_iter=1000, class_weight="balanced"))])

# 4. Cross-validate on the RIGHT metric, not accuracy.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="average_precision")
print(scores.mean(), scores.std())

# 5. Fit on train, evaluate ONCE on the held-out test at the end.
```

Why this shape scores well: the `Pipeline` makes preprocessing leakage
structurally impossible, CV gives an honest estimate with spread, and
`average_precision` (PR-AUC) is honest under imbalance. Say each of those out loud.

---

## Validation checklist

- [ ] Did I split before touching the data with any fitted transform?
- [ ] Are all transforms inside the Pipeline, fit on train only?
- [ ] Is the metric right for the task and the balance? (Not accuracy on imbalance.)
- [ ] Did I cross-validate, and report mean and std, not one split?
- [ ] If there is a time or group key, did I use `TimeSeriesSplit` or `GroupKFold`?
- [ ] Did I check the confusion matrix, not just a scalar?
- [ ] Is the test set touched exactly once, at the very end?
- [ ] Does the number pass a sanity check given the base rate?

---

## Baseline-critique checklist (criterion 6)

When handed someone else's baseline, scan for these in order of impact. State the
flaw, its impact, and the fix. This is a checklist you can recite under pressure.

1. **Target leakage.** A feature that encodes the outcome or is measured after it.
   Fix: drop it, or restrict to prediction-time features. Highest impact, check first.
2. **Preprocessing leakage.** Scaler, imputer or encoder fit on the full dataset
   before splitting. Fix: move it inside a Pipeline fit on train only.
3. **Wrong metric.** Accuracy on an imbalanced target. Fix: PR-AUC or ROC-AUC,
   plus precision and recall at a chosen threshold.
4. **No cross-validation.** A single split reported as the result. Fix: StratifiedKFold,
   report mean and std.
5. **Reporting train performance.** Evaluating on data the model saw. Fix: held-out test.
6. **Duplicates across split.** `drop_duplicates` missing, or group key straddling
   train and test. Fix: dedupe first, GroupKFold on the key.
7. **Default threshold on imbalance.** 0.5 cutoff when positives are rare.
   Fix: tune the threshold for the product's precision/recall tradeoff.
8. **Dropping missing rows.** `dropna()` that biases the sample. Fix: impute and add
   a missing-indicator when missingness is informative.
9. **No seed.** Irreproducible. Fix: `random_state` everywhere.
10. **Data hygiene.** Outliers not clipped, string columns reaching a numeric model,
    high-cardinality id one-hot-encoded into thousands of columns.

Say it as: "The headline number is misleading. The baseline fits the scaler on all
the data and uses a post-outcome feature, so it leaks. Accuracy also hides the
imbalance. I would move preprocessing into a Pipeline, drop the leak, and report
PR-AUC under cross-validation. I expect the real number to drop a lot, which is the
honest result."

---

## Tradeoff talking points (one sentence each, use as needed)

- **Model choice:** "Logistic regression as a baseline for interpretability and
  speed; gradient boosting if the gain beats one CV std and the latency budget allows."
- **Metric:** "PR-AUC over ROC-AUC here because positives are rare and we care about
  ranking the positives, not the many easy negatives."
- **Split:** "Stratified k-fold for an honest estimate; time-based split if there is
  drift, because random split leaks the future."
- **Imbalance:** "class_weight balanced or threshold tuning over resampling first,
  because they are simpler and do not distort calibration."
- **Features:** "Drop the leaky watch-time feature even though it boosts the score,
  because it does not exist at prediction time."
- **Calibration:** "If a downstream system thresholds the probability, I calibrate;
  if it only ranks, AUC is enough and calibration is optional."

---

## Narrating AI use (so it scores, see AI_ASSIST_PLAYBOOK.md)

- "I know the ColumnTransformer shape I want; I will have the assistant scaffold it
  and then check it fits on train only."
- "The assistant suggested fitting the scaler before the split. That leaks, so I am
  moving it inside the Pipeline."
- "I will not paste that blindly; let me read it and run a shape check first."

Catching the assistant is a stronger signal than never needing it.
