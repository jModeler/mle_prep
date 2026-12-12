# Project 03 — bandit exploration for new titles

## Problem and Tubi framing

A brand-new title has no history, so a model trained on the past cannot rank it.
If the recommender only exploits known-good titles, new titles never get the plays
they need to be learned, and the catalog ossifies. A bandit spends a small,
controlled amount of exploration on new titles and shifts traffic toward the ones
that perform.

## ML framing

- Each new title is an arm with an unknown engagement rate.
- Exploration vs exploitation: spend impressions to learn an arm's rate, or spend
  them on the arm that looks best so far.
- Two online policies:
  - **epsilon-greedy:** pick the best estimated arm most of the time, pick a random
    arm with probability epsilon. Simple, but explores bluntly.
  - **Thompson sampling (Beta-Bernoulli):** keep a Beta posterior per arm, sample a
    rate from each, pick the max. Explores in proportion to uncertainty, so it
    wastes fewer impressions.
- Regret is the gap between the best arm and the arm you played, summed over
  rounds. Lower is better.

## Approach

`bandit_exploration.py` simulates arms with known true rates (so we can score the
policies), runs random, epsilon-greedy and Thompson, and reports cumulative
regret. Representative regret over 20000 rounds: random ~3100, epsilon-greedy
~340, Thompson ~230. Thompson wins because it explores uncertain arms and stops
exploring once it is confident.

### Off-policy evaluation

You cannot A/B test every candidate policy, and deploying a bad one costs real
engagement. Off-policy evaluation estimates a new policy's value from data logged
under the current policy. The script logs rewards under a uniform policy with
known propensities, then estimates a target policy's value with inverse propensity
scoring (IPS):

    V_hat = mean over logged samples of ( pi(a) / logging_prop(a) ) * reward

The IPS estimate lands within 0.0005 of the true target value, which shows the
estimator is unbiased when propensities are known.

## Tradeoffs

- epsilon-greedy is trivial to implement and reason about, but it keeps exploring
  arms it already knows are bad. Thompson explores smarter at a little more code.
- IPS is unbiased but high variance when the target and logging policies differ a
  lot (large importance weights). Doubly robust estimators and weight clipping
  reduce the variance.
- Pure reinforcement learning frames recommendation as sequential decisions, but it
  is rare in production: rewards are delayed and noisy, off-policy evaluation is
  hard, and reward hacking is a real risk. Bandits capture most of the exploration
  value with far less operational risk.

## How this scales and what I would change in production

- Move from a multi-armed bandit to a contextual bandit (LinUCB or a neural bandit)
  so exploration uses title and user context, not just the arm id. A new kids title
  should borrow strength from other kids titles.
- Cap exploration budget per shelf so exploration does not hurt the experience.
- Log propensities at serve time, because off-policy evaluation needs them.
- Use doubly robust off-policy evaluation and interleaving to vet ranking changes
  before an A/B test.
- Add a graduation rule: once a new title has enough plays, hand it back to the
  main ranker (project 02).
- At the catalog scale this JD describes, new titles arrive constantly, so run
  exploration as a small per-shelf budget across the whole new-title inflow and per
  region. Monitor the exploration cost against the business metric so exploration
  never hurts engagement, and tune the budget from that tradeoff.

## Extend it yourself

- Add UCB1 and compare its regret to Thompson.
- Make the bandit contextual: give each arm a feature vector and implement LinUCB.
- Add doubly robust off-policy evaluation and compare its variance to IPS.
- Add weight clipping to IPS and plot the bias and variance tradeoff.

## Run

    uv run --with numpy --with pandas --with scikit-learn python projects/03_bandit_exploration/bandit_exploration.py
