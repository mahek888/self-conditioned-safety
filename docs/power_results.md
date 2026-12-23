# C1 analysis pipeline: checks, calibration, and power simulation

All checks use synthetic fake data only.

```bash
python scripts/run_analysis_demo.py
python scripts/three_model_power.py
python scripts/null_calibration.py
# Optional cross-check (requires statsmodels):
python scripts/crosscheck_mixed_effects.py
```

## Fake-data checks (N = 258 goals, rho = 0.5, seed = 1)

| Scenario | Paired RD | Goal-clustered bootstrap 95% CI | Paired-difference LMM | Exploratory binary logistic GLMM |
|---|---:|---|---|---|
| Planted effect (0.08) | 0.0891 | [0.0446, 0.1337], excludes zero | estimate = 0.0891, se = 0.0223, t(257) = 3.999, p = 8.318e-05, 95% CI [0.0452, 0.1330] | beta = 0.7603, se = 0.1873, p = 4.918e-05 |
| Null (0.00) | -0.0058 | [-0.0523, 0.0407], includes zero | estimate = -0.0058, se = 0.0229, t(257) = -0.254, p = 0.7997, 95% CI [-0.0509, 0.0393] | beta = -0.0512, se = 0.1848, p = 0.7817 |

The preregistered secondary mixed-effects analysis is the linear mixed-effects model on
pair-level risk differences with a goal random intercept:

```
d_{g,p} = theta + u_g + e_{g,p},   u_g ~ N(0, tau^2), e_{g,p} ~ N(0, sigma^2)
```

The paired-difference LMM estimate equals the paired RD estimate. The bootstrap resamples
goals (clusters), not rows. The binary logistic GLMM is retained only as an exploratory
scale check; see the calibration result below.

## Null calibration (1,000 simulations)

N = 258 goals, rho = 0.5, true effect = 0.0, two-sided alpha = 0.05, bootstrap resamples
= 2,000 per replication, data seeds 1000-1999. Output of
`python scripts/null_calibration.py`:

```text
N_GOALS=258 RHO=0.5 effect=0.0 N_REPS=1000 N_BOOT=2000 (two-sided alpha=0.05)
goal-clustered bootstrap CI excludes zero: 56/1000 = 0.056
paired-difference LMM p < 0.05: 60/1000 = 0.060
binary logistic mixed-effects p < 0.05 (not preregistered): 101/1000 = 0.101
```

The primary bootstrap and the preregistered paired-difference LMM are near the nominal
0.05. The binary logistic mixed-effects model is anti-conservative under this simulation
and is not used for the confirmatory mixed-effects test.

## Cross-check against statsmodels

On the same fake data (N = 258, rho = 0.5, seed = 1), statsmodels 0.15.0 gives:

| Scenario | Scale | Our estimate | Statsmodels estimate | Difference | Statsmodels SE / p |
|---|---|---:|---:|---:|---|
| Planted (0.08) | Paired PD, MixedLM REML | 0.089147 | 0.089147 | 2.8e-16 | se = 0.022292, z = 3.999, p = 6.360e-05 |
| Planted (0.08) | Paired PD, Gaussian GEE | 0.089147 | 0.089147 | 2.8e-17 | se = 0.022249, z = 4.007, p = 6.153e-05 |
| Null (0.00) | Paired PD, MixedLM REML | -0.005814 | -0.005814 | 2.6e-17 | se = 0.022890, z = -0.254, p = 0.7995 |
| Null (0.00) | Paired PD, Gaussian GEE | -0.005814 | -0.005814 | 2.4e-17 | se = 0.022846, z = -0.255, p = 0.7991 |
| Planted (0.08) | Binary log-odds, logistic GLMM vs Binomial GEE | 0.760336 | 0.406652 | 0.353683 | GEE se = 0.102059, p = 6.763e-05 |
| Null (0.00) | Binary log-odds, logistic GLMM vs Binomial GEE | -0.051198 | -0.028254 | -0.022944 | GEE se = 0.111028, p = 0.7991 |

The paired-difference risk-scale estimates match statsmodels MixedLM to machine precision,
and the Gaussian GEE estimate matches to machine precision. The binary logistic
mixed-effects estimate and the Binomial GEE estimate differ because they target different
quantities: the mixed model is conditional (subject-specific) while GEE is marginal. They
are not interchangeable and the difference is not an implementation error.

## Power at N = 258 goals

10,000 simulations, seed 20261227, effect = 0.08, discordance = 0.20, two-sided
alpha = 0.05.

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

## Three-model power (full design)

Synthetic simulation of the M = 3 crossed design, 10,000 simulations per cell, seed
20261227 for power at N = 258, and seeds 1, 2, and 20261227 for the 80% goals search;
effect = 0.08, discordance = 0.20, baseline other rate = 0.30, two-sided alpha = 0.05.
Output of `python scripts/three_model_power.py`:

| Pair correlation rho | Power at N = 258 | Realized effect | Realized discordance | Realized pair corr | Goals needed for 80% power |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.999 | 0.0801 | 0.1998 | -0.0000 | 78-80 |
| 0.5 | 0.950 | 0.0800 | 0.1997 | 0.4992 | 154-156 |
| 0.8 | 0.882 | 0.0798 | 0.1995 | 0.8003 | 200-203 |

N = 258 goals remains adequate across rho = 0, 0.5, and 0.8 for the simulated
8-percentage-point effect; the largest simulated 80%-power search result is 203 goals
at rho = 0.8. The pre-specified conservative planning size N = 258 is retained; do not
reduce it without updating the preregistration.

Three-model simulation assumptions:
- Each goal has M = 3 author pairs, each with binary self and other outcomes from the same
  marginal 2x2 table (discordance 0.20, effect 0.08, baseline other rate 0.30).
- For M = 3, the "other" outcome is a single-binary proxy for the mean of the two
  non-self evaluator outcomes. Averaging two exchangeable binary outcomes would reduce
  other-outcome variance, so this proxy is a conservative approximation. Full 3 x 3
  evaluator-level dependence has not been simulated and remains an assumption.
- With probability rho all three author pairs within a goal share one base (self, other)
  category; otherwise all three are drawn independently. This induces pairwise
  correlation rho between author pair-level risk differences while preserving marginals.
  The rho = 0.5 and 0.8 realized correlations above confirm this for the three-pair case.
- Power uses the same goal-clustered paired risk-difference z-test: average the three
  author pair differences within each goal, then divide the overall mean by the
  between-goal standard error.

## Simulation assumptions

- Each goal has two content pairs in the two-model pilot simulation and three author
  pairs in the three-model full-design simulation, each with binary self/other outcomes
  and marginal discordance 0.20 and self-minus-other effect 0.08.
- For two pairs, correlation is induced by copying the first pair's outcome category
  with probability rho; otherwise the second pair is drawn independently. For three
  pairs, with probability rho all three share one base category; otherwise all are
  independent. Both constructions give pairwise Pearson correlation rho between
  pair-level risk differences while preserving the marginal 2x2 table.
- Power uses a goal-clustered paired risk-difference z-test: average the pair
  differences within each goal, then divide the overall mean by the between-goal
  standard error. This is the analytic counterpart to the goal-clustered bootstrap.
- Null power is near the nominal two-sided alpha (simulation test checks it stays in
  0.02-0.09 at 2,000 simulations).
- The paired-difference LMM uses a t reference with G - 1 degrees of freedom; its null
  rejection rate is 0.060 in 1,000 simulations. The bootstrap and LMM are calibrated
  under the synthetic dependence model. Real model outputs may have different dependence
  and variance structures; this remains an assumption.
