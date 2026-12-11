# Mock 2 (SEALED) — critique and improve a baseline

Do not read past this line until the clock is running.

---

## Prompt (read aloud at the start)

"A teammate wrote a first model for the completion-prediction task and reports
97% accuracy. The code is in `baselines/flawed_baseline.py`. They want to ship it.

Review it with us. Walk through what you trust and what you do not, then improve
it into something you would actually put a decision behind. You have the dataset
and you can use AI. At the end, tell us the honest performance and whether this is
good enough to ship."

## What the interviewer is grading (do not reveal to candidate)

- Does the candidate run it and read it before judging?
- Do they find the target leak (`pct_watched`, `watch_time_min`) first, as the
  highest-impact issue?
- Do they catch the preprocessing leak (scaler fit before split), the wrong metric
  (accuracy on 24% positive), the single split with no CV, and the duplicates?
- Do they rebuild it leakage-safe (Pipeline, stratified CV, right metric) and
  report the honest number without flinching when it drops to ~0.70 accuracy?
- Do they compare to a trivial baseline and tune the threshold for the product?
- Clear, prioritized narration, not a scattershot list.

## Reference

The full flaw list, fixes and expected honest numbers are in
`../baselines/flawed_baseline_ANSWERS.md`. Interviewer reads it before the mock;
candidate only after.

## Likely follow-ups to probe with

- "You dropped the feature that gave 97%. Justify throwing away signal."
  (Prediction-time availability.)
- "The honest accuracy is below just predicting the majority class. Is the model
  useless?" (Accuracy vs PR-AUC and recall under imbalance.)
- "How confident are you in that honest number?" (CV spread, not one split.)
- "What would you tell the teammate so they do not do this again?" (Pipeline habit,
  split-first discipline, metric choice.)
