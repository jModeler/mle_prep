# Project 06 — full-stack pipeline lifecycle

The Tubi JD lists the whole pipeline, not only the model: data extraction, feature
development, model training, testing, deployment, then monitoring and optimizing
the deployed model against business goals. This project runs every stage on the
sessions data so you can speak to the lifecycle an MLE owns, end to end.

## The stages, mapped to the JD

| JD phrase | Stage in `pipeline_lifecycle.py` |
|---|---|
| data extraction | `extract_data` pulls a labeled training window |
| feature development | `build_features` drops leaks and ids, defines numeric and categorical features |
| model training | `build_pipeline` plus `train_and_test` fit a leakage-safe Pipeline |
| testing | held-out PR-AUC plus a bootstrap confidence interval on accuracy |
| deployment | `save_artifact` / `load_artifact` package and load one serving object |
| serve | `batch_infer` and `single_infer` score a batch and a single request |
| monitor and optimize | PSI feature drift and a serving performance check that flags a retrain |

## Why each choice

- **One Pipeline artifact.** Preprocessing and model travel together in a single
  joblib object. This is what prevents the train-serve skew where the offline
  transform and the online transform drift apart. The script asserts the reloaded
  artifact scores identically to the in-memory model.
- **Leaks dropped at the feature stage.** `watch_time_min` and `pct_watched` are
  measured after the outcome, so they are removed before training. Leak handling is
  a pipeline concern, not an afterthought.
- **PR-AUC, not accuracy.** The positive rate is about 24%, so accuracy flatters a
  lazy model. The script still reports an accuracy confidence interval to show the
  bootstrap, but the decision metric is PR-AUC.
- **PSI for drift.** Population Stability Index compares a feature's serving
  distribution to its training distribution. Above 0.2 is a material shift. The
  script injects a realistic covariate shift (a growth campaign skews users
  younger), PSI catches it, and the serving PR-AUC drop then trips the retrain flag.

## Production concerns to raise in the interview

- **Offline and online feature parity.** The same transform must run in training
  and serving. A shared Pipeline artifact or a feature store with one definition
  prevents skew.
- **Point-in-time correctness.** Features must use only data available before the
  label time. A naive join can pull a future value into a training row, which is a
  time leak.
- **Retraining triggers.** Calendar cadence, a drift alarm (PSI), or a performance
  regression against a holdout. This script shows the last two.
- **Rollout.** Shadow the new model, then canary a small traffic slice, then ramp,
  with rollback on a guardrail metric. Monitor business goals (watch time, ad
  revenue), not only the offline metric.
- **Monitoring the full stack.** Feature drift, prediction drift, label delay and
  latency, each with an alarm and an owner.

## Extend it yourself

- Add prediction drift (PSI on the output score) alongside feature drift.
- Add a label-delay simulation and compute the metric only once labels arrive.
- Add a champion-challenger step: train a second model and gate promotion on a
  paired bootstrap comparison from `../eval_utils.py`.
- Add latency measurement around `single_infer` and set a budget.

## Run

    uv run --with numpy --with pandas --with scikit-learn python projects/06_pipeline_lifecycle/pipeline_lifecycle.py

It writes `model_artifact.joblib` next to the script (git-ignored) and prints a
stage-by-stage trace ending with "all checks passed".
