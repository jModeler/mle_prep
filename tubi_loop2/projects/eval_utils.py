"""
Evaluation statistics shared across the projects.

The JD asks for statistics: hypothesis testing, regression analysis and
performance evaluation metrics. A single point metric (Recall@10 = 0.73) is not
enough to decide between two models. You need a confidence interval on the metric
and a test of whether one model really beats another, or whether the gap is noise.

This module does both with the bootstrap, in pure numpy:
  - bootstrap_ci: a confidence interval on a metric computed per unit (per user
    or per example).
  - paired_bootstrap_compare: a paired test of model A minus model B on the same
    units, returning the mean gap, its interval and the probability A beats B.

Run the self-check:
    uv run --with numpy python projects/eval_utils.py
"""

import numpy as np

DEFAULT_N_BOOT = 2000       # bootstrap resamples
DEFAULT_ALPHA = 0.05        # 95% interval
DEFAULT_SEED = 42


def bootstrap_ci(values, n_boot=DEFAULT_N_BOOT, alpha=DEFAULT_ALPHA,
                 seed=DEFAULT_SEED):
    """Return (mean, lo, hi) for the mean of per-unit values.

    `values` is one number per evaluation unit, for example a 0/1 hit per user
    for Recall@K, or a per-example error for a regression metric. The bootstrap
    resamples units with replacement and reports the percentile interval.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = values[idx].mean()
    lo = np.percentile(means, 100 * (alpha / 2))
    hi = np.percentile(means, 100 * (1 - alpha / 2))
    return float(values.mean()), float(lo), float(hi)


def paired_bootstrap_compare(a_values, b_values, n_boot=DEFAULT_N_BOOT,
                             alpha=DEFAULT_ALPHA, seed=DEFAULT_SEED):
    """Compare model A against model B on the SAME units (paired).

    Both inputs are per-unit metric values aligned by unit, for example each
    user's 0/1 hit under model A and under model B. Pairing cancels the
    user-to-user variance, so the test has more power than comparing two
    independent means.

    Returns a dict with the mean gap (A minus B), its confidence interval and
    prob_a_better, the fraction of bootstrap resamples where A beats B. A gap
    whose interval excludes 0 is significant at the given alpha.
    """
    a = np.asarray(a_values, dtype=float)
    b = np.asarray(b_values, dtype=float)
    assert len(a) == len(b), "paired compare needs aligned, equal-length inputs"
    diff = a - b
    rng = np.random.default_rng(seed)
    n = len(diff)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[i] = diff[idx].mean()
    lo = np.percentile(boot, 100 * (alpha / 2))
    hi = np.percentile(boot, 100 * (1 - alpha / 2))
    return {
        "mean_gap": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "prob_a_better": float((boot > 0).mean()),
        "significant": bool(lo > 0 or hi < 0),
    }


def _self_check():
    rng = np.random.default_rng(DEFAULT_SEED)
    # model A hits 70% of users, model B hits 55%, paired on the same users
    n_users = 500
    a_hits = (rng.random(n_users) < 0.70).astype(int)
    b_hits = (rng.random(n_users) < 0.55).astype(int)

    mean, lo, hi = bootstrap_ci(a_hits)
    print(f"model A Recall mean {mean:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    assert lo < mean < hi

    cmp = paired_bootstrap_compare(a_hits, b_hits)
    print(f"A minus B gap {cmp['mean_gap']:.3f}  "
          f"95% CI [{cmp['ci_low']:.3f}, {cmp['ci_high']:.3f}]  "
          f"prob A better {cmp['prob_a_better']:.3f}  "
          f"significant {cmp['significant']}")
    assert cmp["mean_gap"] > 0
    assert cmp["significant"], "a 15-point gap on 500 users should be significant"

    # a null case: two models with the same hit rate should not look significant
    c_hits = (rng.random(n_users) < 0.70).astype(int)
    null = paired_bootstrap_compare(a_hits, c_hits)
    print(f"null gap {null['mean_gap']:.3f}  significant {null['significant']}")

    print("all checks passed")


if __name__ == "__main__":
    _self_check()
