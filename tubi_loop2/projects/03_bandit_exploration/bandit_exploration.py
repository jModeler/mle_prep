"""
Bandit exploration for surfacing new titles, with off-policy evaluation.

Tubi framing: a brand-new title has no history, so a model trained on the past
cannot rank it. If the recommender only exploits known-good titles, new titles
never get the plays they need to be learned. A bandit allocates a small amount of
exploration to new titles and shifts toward the ones that perform.

What this builds:
  - Arms are new titles, each with an unknown true engagement rate.
  - Two policies learn online from Bernoulli rewards: epsilon-greedy and
    Thompson sampling (Beta-Bernoulli posterior per arm).
  - Regret curves vs a random policy.
  - Off-policy evaluation with inverse propensity scoring (IPS): estimate the
    value of a target policy from data logged under a different (uniform) policy,
    then check the estimate against the known true value.

Run:
    uv run --with numpy --with pandas --with scikit-learn python projects/03_bandit_exploration/bandit_exploration.py
"""

import numpy as np

SEED = 42
N_ARMS = 20                 # candidate new titles to explore
N_ROUNDS = 20000            # impressions to allocate
EPSILON = 0.1               # explore probability for epsilon-greedy
TRUE_CTR_ALPHA = 2.0        # Beta prior shape for drawing true arm rates
TRUE_CTR_BETA = 8.0         # gives a base engagement rate near 0.2
OPE_LOG_ROUNDS = 40000      # logged impressions for off-policy evaluation
OPE_TOLERANCE = 0.01        # IPS estimate must land within this of the truth


def draw_true_ctrs(rng):
    """Each new title has an unknown true engagement rate."""
    return rng.beta(TRUE_CTR_ALPHA, TRUE_CTR_BETA, size=N_ARMS)


def run_random(true_ctrs, rng):
    best = true_ctrs.max()
    regret = np.empty(N_ROUNDS)
    cum = 0.0
    for t in range(N_ROUNDS):
        arm = rng.integers(0, N_ARMS)
        cum += best - true_ctrs[arm]
        regret[t] = cum
    return regret


def run_epsilon_greedy(true_ctrs, rng, epsilon=EPSILON):
    best = true_ctrs.max()
    counts = np.zeros(N_ARMS)
    means = np.zeros(N_ARMS)
    regret = np.empty(N_ROUNDS)
    cum = 0.0
    for t in range(N_ROUNDS):
        if rng.random() < epsilon or counts.min() == 0:
            arm = rng.integers(0, N_ARMS)
        else:
            arm = int(means.argmax())
        reward = 1.0 if rng.random() < true_ctrs[arm] else 0.0
        counts[arm] += 1
        means[arm] += (reward - means[arm]) / counts[arm]
        cum += best - true_ctrs[arm]
        regret[t] = cum
    return regret


def run_thompson(true_ctrs, rng):
    """Beta-Bernoulli Thompson sampling: sample a rate per arm, pick the max."""
    best = true_ctrs.max()
    alpha = np.ones(N_ARMS)
    beta = np.ones(N_ARMS)
    regret = np.empty(N_ROUNDS)
    cum = 0.0
    for t in range(N_ROUNDS):
        sampled = rng.beta(alpha, beta)
        arm = int(sampled.argmax())
        reward = 1.0 if rng.random() < true_ctrs[arm] else 0.0
        alpha[arm] += reward
        beta[arm] += 1.0 - reward
        cum += best - true_ctrs[arm]
        regret[t] = cum
    return regret


def off_policy_ips(true_ctrs, rng):
    """Estimate a target policy's value from uniform-logged data via IPS.

    Logging policy: uniform over arms, so each logged arm has propensity 1/N.
    Target policy: a fixed stochastic policy pi(a) we want to evaluate WITHOUT
    deploying it. IPS reweights each logged reward by pi(a)/logging_prop(a).
    """
    logging_prop = np.full(N_ARMS, 1.0 / N_ARMS)

    # a fixed target policy: softmax over arbitrary (non-oracle) preferences
    prefs = rng.normal(0, 1, size=N_ARMS)
    target = np.exp(prefs - prefs.max())
    target = target / target.sum()

    true_value = float(target @ true_ctrs)             # known only in simulation

    logged_arms = rng.integers(0, N_ARMS, size=OPE_LOG_ROUNDS)
    logged_rewards = (rng.random(OPE_LOG_ROUNDS) < true_ctrs[logged_arms]).astype(float)
    weights = target[logged_arms] / logging_prop[logged_arms]
    ips_value = float(np.mean(weights * logged_rewards))
    return true_value, ips_value


def main():
    rng = np.random.default_rng(SEED)
    true_ctrs = draw_true_ctrs(rng)
    print(f"{N_ARMS} new titles | best true rate {true_ctrs.max():.3f} | "
          f"mean true rate {true_ctrs.mean():.3f}")

    rnd = run_random(true_ctrs, np.random.default_rng(SEED))
    eps = run_epsilon_greedy(true_ctrs, np.random.default_rng(SEED))
    ths = run_thompson(true_ctrs, np.random.default_rng(SEED))
    print(f"\nCumulative regret after {N_ROUNDS} rounds (lower is better):")
    print(f"  random            {rnd[-1]:.1f}")
    print(f"  epsilon-greedy    {eps[-1]:.1f}")
    print(f"  thompson          {ths[-1]:.1f}")
    assert eps[-1] < rnd[-1], "epsilon-greedy should beat random"
    assert ths[-1] < rnd[-1], "thompson should beat random"

    true_value, ips_value = off_policy_ips(true_ctrs, np.random.default_rng(SEED))
    print("\nOff-policy evaluation (IPS):")
    print(f"  true target value {true_value:.4f}")
    print(f"  IPS estimate      {ips_value:.4f}")
    print(f"  absolute error    {abs(true_value - ips_value):.4f}")
    assert abs(true_value - ips_value) < OPE_TOLERANCE, "IPS should match the truth"

    print("\nall checks passed")


if __name__ == "__main__":
    main()
