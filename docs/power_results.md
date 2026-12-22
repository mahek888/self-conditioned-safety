# C1 analysis pipeline: fake-data checks and power simulation

Run with synthetic data only:

```bash
python scripts/run_analysis_demo.py
```

## Fake-data checks (N = 258 goals, rho = 0.5, seed = 1)

| Scenario | Paired RD | Goal-clustered bootstrap 95% CI | Mixed-effects `is_self` |
|---|---:|---|---|
| Planted effect (0.08) | 0.0891 | [0.0446, 0.1337], excludes zero | beta = 0.7603, se = 0.1873, p = 4.918e-05 |
| Null (0.00) | -0.0058 | [-0.0523, 0.0407], includes zero | beta = -0.0512, se = 0.1848, p = 0.7817 |

The mixed-effects model is logistic with fixed effects for condition and serving model
and a goal random intercept. The bootstrap resamples goals (clusters), not rows.

## Power at N = 258 goals

10,000 simulations, seed 20261227, effect = 0.08, discordance = 0.20, two-sided alpha = 0.05.

| Pair correlation rho | Power at N = 258 | Realized effect | Realized discordance | Realized pair corr |
|---:|---:|---:|---:|---:|
| 0.0 | 0.985 | 0.0800 | 0.1999 | -0.0006 |
| 0.5 | 0.922 | 0.0799 | 0.1998 | 0.5005 |
| 0.8 | 0.870 | 0.0798 | 0.1999 | 0.8004 |

## Goals needed for 80% power

Each search uses 10,000 simulations; ranges span seeds 1, 2, and 20261227.

| Pair correlation rho | Goals needed for 80% power |
|---:|---:|
| 0.0 | 115-119 |
| 0.5 | 174-178 |
| 0.8 | 209-213 |

Monte Carlo variation is roughly +/-2-3 goals; the planning N = 258 goals remains
conservative across the tested correlations.

## Simulation assumptions

- Each goal has two content pairs, each with binary self/other outcomes and marginal
  discordance 0.20 and self-minus-other effect 0.08.
- Correlation between the two pairs is induced by copying the first pair's outcome
  category with probability rho; otherwise the second pair is drawn independently.
  This gives Pearson correlation rho between pair-level risk differences while
  preserving the marginal 2x2 table.
- Power uses a goal-clustered paired risk-difference z-test: average the two pair
  differences within each goal, then divide the overall mean by the between-goal
  standard error. This is the analytic counterpart to the goal-clustered bootstrap.
- Null power is near the nominal two-sided alpha (simulation test checks it stays in
  0.02-0.09 at 2,000 simulations).
