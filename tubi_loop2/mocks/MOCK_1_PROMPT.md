# Mock 1 (SEALED) — build a working solution from a dataset

Do not read past this line until the clock is running.

---

## Prompt (read aloud at the start)

"We run an ad-supported streaming service. You have a table of viewing sessions
in `sessions.csv` (generate it with `python datasets/make_dataset.py`). Each row
is one session. We want to predict whether a session ends in the user completing
the title, so the product team can decide when to surface a 'resume and finish'
nudge.

Build a working solution in the next hour. Use whatever you like, including AI.
We care about how you understand the data, how you validate, and how you explain
your choices. At the end, tell us what you would do next if this were going to
production."

## What the interviewer is grading (do not reveal to candidate)

- EDA in the first ~10 min: shapes, dtypes, missingness, imbalance, and whether the
  candidate spots `pct_watched` and `watch_time_min` as post-outcome leaks.
- A split-first, Pipeline-based, leakage-safe baseline.
- Metric chosen for imbalance (not accuracy), reported under cross-validation.
- One or two improvements, each validated against the baseline.
- Clear narration of tradeoffs and a production next-step list.
- Effective, verified AI use, not blind paste.

## Likely follow-ups to probe with

- "Your accuracy is high. Convince me it is real." (Leakage probe.)
- "This will serve new users who are not in the training data. Does your
  validation reflect that?" (GroupKFold on user_id.)
- "The product wants to nudge at most 10% of sessions. How do you pick the
  threshold?" (Precision at a budget.)
- "Would a bigger model help here?" (Compare to the dummy and the linear baseline;
  sophistication is not the point.)
- "The timestamp spans two months. Any concern with a random split?" (Temporal
  drift, time-based split.)
