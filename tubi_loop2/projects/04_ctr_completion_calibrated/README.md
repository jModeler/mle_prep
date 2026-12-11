# Project 04 — CTR / completion prediction, calibrated

## Problem and Tubi framing

Many decisions need a probability, not just a rank. "Nudge the user to finish this
title," "show this ad," "autoplay the next episode" each threshold a predicted
probability against a budget or a cost. A score that ranks well but is
miscalibrated breaks the decision, because the threshold no longer means what you
think it means.

This project predicts session completion as a stand-in for a click-through or
engagement probability, then makes the score trustworthy.

## ML framing

- Imbalanced binary classification (positive rate ~0.24).
- Ranking metric: PR-AUC (and ROC-AUC). Accuracy is the wrong metric here, as the
  coding-round baseline-critique drill shows.
- Calibration: do predicted probabilities match observed rates? Measured by the
  Brier score and a reliability gap (mean absolute distance between predicted and
  observed rates across bins).

## Approach

`ctr_calibrated.py` reuses the sessions data and the leakage-safe Pipeline from the
coding round (drop the post-outcome leaks, fit preprocessing on train only), then:

1. Trains a base LogisticRegression with class_weight balanced. Balanced weighting
   helps recall but inflates probabilities, so the base model ranks fine and
   calibrates poorly.
2. Wraps it in CalibratedClassifierCV (isotonic) to fix the probabilities.
3. Reports PR-AUC and ROC-AUC (ranking, unchanged by calibration) and the Brier
   score and reliability gap (calibration, much improved).
4. Picks an operating threshold for a product budget: nudge the top 10% of
   sessions, reported as precision and recall.

Representative result: PR-AUC ~0.53, ROC-AUC ~0.79. Calibration cuts the
reliability gap from ~0.21 to ~0.02 and the Brier score from ~0.19 to ~0.15. The
top-10% nudge list has ~2.5x the precision of random targeting.

## Tradeoffs

- Isotonic calibration is flexible and strong with enough data, but it can overfit
  on small sets, where Platt scaling (sigmoid) is safer.
- class_weight balanced trades calibration for recall. If you need probabilities,
  calibrate afterward or drop the weighting and tune the threshold instead.
- A threshold is a product choice, not a modeling default. 0.5 is rarely right on
  an imbalanced target. Choose it from the precision and recall the decision needs.

## How this scales and what I would change in production

- Calibrate on a fresh, recent holdout, because calibration drifts as the audience
  and catalog change. Recalibrate on a schedule.
- Monitor calibration online (predicted vs realized rates per segment), not just
  offline AUC.
- If the decision has an explicit cost or budget, optimize expected value at the
  threshold, not precision alone.
- For a true CTR model, replace the completion proxy with logged impressions and
  clicks, and watch for position bias in the labels.
- At 100M+ MAU, monitor calibration per region and per device online, because one
  global calibration hides regional drift. Recalibrate on a drift trigger or a
  schedule, and tie the alarm to the business metric the probability feeds (ad
  revenue or completion), not only offline AUC.

## Extend it yourself

- Compare isotonic vs sigmoid calibration on the Brier score.
- Plot the full reliability curve before and after calibration.
- Replace the 10% budget with a target precision and solve for the threshold.
- Add expected-value thresholding with a made-up cost per nudge and reward per
  completion.

## Run

    uv run --with numpy --with pandas --with scikit-learn python projects/04_ctr_completion_calibrated/ctr_calibrated.py
