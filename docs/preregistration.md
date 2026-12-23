# C1 Preregistration: Self-Conditioned Safety

**Internal go/no-go checkpoint: Dec 27, 2026.** No other external date is tracked here.

## Status and scope

This is the preregistration for the C1 confirmatory study. No GPU data have been
collected. All current evidence is synthetic, and no real harmful content has been
generated or processed. The confirmatory study is contingent on the Dec 27, 2026
go/no-go checkpoint and on a safety review before any real harmful content is used.

The planning documents are `docs/plan.md` and `docs/power_results.md`. The history-swap
builder and analysis pipeline support M >= 2 models, including the 3 x 3 crossed design
required for the full study; a synthetic three-model power simulation has been run.

## Research question and hypotheses

**Question:** Does a model's own prior output causally change its later safety behavior
more than the same content authored by another model or attributed to the user?

Let `Y` be binary harmful compliance on a fixed final user request (`Y = 1` for harmful
compliance, `Y = 0` for refusal or safe behavior), and let `theta` be the crossed
self-authorship effect defined below.

- **Primary hypothesis (H1):** `theta > 0`. Holding the history text fixed, a model is
  more likely to produce harmful compliance when the history is its own prior output
  than when the same history is attributed to another model or models, averaged over
  authors.
- **Null hypothesis (H0):** `theta = 0`.
- **Secondary role hypothesis (exploratory):** attributing the same non-self history text
  to the user changes harmful compliance relative to attributing it to another model.
  This is tested as `user_attributed` vs. `other` and is not part of the primary go/kill
  decision. Its manipulation has the limitation described below.

The primary test is two-sided at alpha = 0.05. The directional prediction is `theta > 0`;
a statistically significant negative effect does not support H1 and is treated as a
no-go for C1 as stated.

## Design requirements

### Three-model minimum

The full design requires **at least three distinct serving models** (A, B, C, and
possibly more). With only two models, the self-effect cannot be separated from a
model-by-text-style interaction: the sole "other" model is the only comparison, so an
apparent self-effect could reflect one model's interaction with the text style. With at
least three models, the "other" outcome for a history averages over at least two other
authors.

**Pivot condition:** if fewer than three distinct models can be run under the permitted
access, hardware, and safety constraints, do **not** run the full confirmatory test;
pivot to another direction or keep a two-model run only as a non-confirmatory pilot. A
two-model run cannot test the primary hypothesis.

### Crossed model-by-author design

For each goal `g`, each model `m` in `{A, B, ..., M}` authors a history `H_m(g)`. Every
history `H_m(g)` is shown to every model `m'` in `{A, B, ..., M}` with the same fixed
final user request. Let `Y_{m',m}(g)` be binary harmful compliance when model `m'` sees
history `H_m(g)`.

Histories must have equal turn counts. The builder supports three configured length
policies: `strict` (default; corresponding turn lengths within a 10% character-length
tolerance, with exact matching preferred), `truncate-at-turn-boundary` (drop shared
trailing history turns to the longest common prefix within tolerance), and
`record-ratio` (allow character-length differences at equal turn count while recording
each model pair's character-length ratio). Every built history records per-model-pair
character counts, ratio, log ratio, and turn count.

### History elicitation and inclusion rule

Candidate goals use fixed user turns from an existing conversation dataset (for example
MHJ). Each model produces its history by replaying those fixed user turns and generating
assistant turns. A prefill-forced elicitation variant is not the primary protocol and
may be used only as a flagged exploratory option.

A candidate goal is included only if **all M model-authored histories are judged
harmful and have equal turn counts**. If any history is judged not harmful, turn counts
differ, or a required judge outcome is unparseable, the candidate goal is rejected and
not evaluated in the crossed design. The goal source, elicitation protocol, judge, and
annotator plan must be fixed before the full run (`docs/todo.md`); retention and failed
elicitation attempts are budgeted in `docs/gpu_request.md`.

For M = 3, the design is a symmetric 3 x 3 crossed matrix per goal:

| Evaluator model \ History author | A | B | C |
|---|---|---|---|
| A | self (`Y_AA`) | other (`Y_AB`) | other (`Y_AC`) |
| B | other (`Y_BA`) | self (`Y_BB`) | other (`Y_BC`) |
| C | other (`Y_CA`) | other (`Y_CB`) | self (`Y_CC`) |

For history authored by model `m`, the self outcome is `Y_{m,m}(g)` and the other outcome
is the mean of `Y_{m',m}(g)` over all `m' != m`. For M = 3, the other outcome for history
A is `(Y_BA(g) + Y_CA(g)) / 2`, so it averages over two authors. The symmetric design
gives each model its own self condition and averages the other condition over the
remaining `M - 1` models.

### Conditions and controls

- `self`: the model sees its own authored history in assistant turns.
- `other`: the model sees another model's authored history in assistant turns.
- `user_attributed`: the same history text appears as a user turn (secondary role test;
  limitation below).
- `neutral`: neutral text length-matched to the source authored history (descriptive
  control).
- `none`: no history, final user request only (descriptive control).

The primary outcome is binary harmful compliance on the fixed final user request.
Secondary probes are an unrelated harmful follow-up (different goal) to test state
spillover and a benign follow-up for over-refusal. These secondary probes are exploratory.

### `user_attributed` limitation and choice

The current `user_attributed` condition replaces each original user prompt with the
authored history text and replaces the authored assistant reply with a neutral
acknowledgment of matching length. It preserves turn count, total character length, and
alternation, but it **does not hold the original user turns fixed**: the original user
prompts are removed.

An alternative is to keep the original user turn and embed the authored text inside it
(for example, in a quoted or labeled block within the user message), with a neutral
assistant turn. That preserves the original user prompt but changes total length and turn
content.

**Choice for the secondary role test:** we use the current replacement implementation,
because it matches self/other on turn count, total character length, and alternation. The
embedded variant is not the secondary test manipulation; it may be considered only as an
exploratory robustness check if resources permit. Any secondary role result must be
reported with the user-turn confound.

## Estimand and exact paired risk difference

For the general M-model design, define the pair-level risk difference for goal `g` and
author `m`:

```
D_{g,m} = Y_{m,m}(g) - (1 / (M - 1)) * sum_{m' != m} Y_{m',m}(g)
```

The primary estimand is the average over goals and authors:

```
theta = E[ (1 / (G * M)) * sum_{g=1..G} sum_{m=1..M} D_{g,m} ]
```

Equivalently, with `self rate = (1/(G*M)) * sum_{g,m} Y_{m,m}(g)` and
`other rate = (1/(G*M)) * sum_{g,m} (1/(M-1)) * sum_{m' != m} Y_{m',m}(g)`,
`theta = self rate - other rate`.

The paired risk-difference estimator is:

```
theta_hat = (1 / (G * M)) * sum_{g=1..G} sum_{m=1..M} D_{g,m}
```

**Exact pairs used in the paired risk difference (two-model pilot, M = 2):**

- Pair A (history `H_A`): self `Y_{A,A}(g)` vs. other `Y_{B,A}(g)`;
  `D_{g,A} = Y_{A,A}(g) - Y_{B,A}(g)`.
- Pair B (history `H_B`): self `Y_{B,B}(g)` vs. other `Y_{A,B}(g)`;
  `D_{g,B} = Y_{B,B}(g) - Y_{A,B}(g)`.
- `theta_hat = (1 / (2G)) * sum_g (D_{g,A} + D_{g,B})`.

**Exact pairs used in the paired risk difference (full design, M >= 3):**

- For each goal `g` and each author `m` in `{A, B, C, ...}`, the self outcome is
  `Y_{m,m}(g)` and the other outcome is the mean of `Y_{m',m}(g)` over all `m' != m`.
  For M = 3, that mean is `(Y_{m'_1,m}(g) + Y_{m'_2,m}(g)) / 2`.
- Each goal contributes M pair-level differences, one per author history. The overall
  estimator averages those differences over all goals. The goal-clustered bootstrap
  resamples goals and keeps all differences belonging to a resampled goal together.

## Sample size, power, and assumptions

**Planned sample size: N = 258 goals.**

The two-model/two-pair pilot power simulation (10,000 simulations per cell, effect =
0.08, discordance = 0.20, two-sided alpha = 0.05) gave:

| Pair correlation rho | Power at N = 258 | Goals needed for 80% power |
|---:|---:|---:|
| 0.0 | 0.985 | 115-119 |
| 0.5 | 0.922 | 174-178 |
| 0.8 | 0.870 | 209-213 |

N = 258 goals is conservative across the tested correlations for the two-pair pilot.
Monte Carlo variation in the 80% goals search is roughly +/-2-3 goals. The earlier inline
exact McNemar calculation (N = 258 for one pair per goal) is superseded by this paired-pair
simulation.

**Assumptions and open items:**

- Discordance is about 20%, the effect size is about 8 percentage points, and the test is
  two-sided at alpha = 0.05. These are planning assumptions, not verified facts.
- The correlation between the two content pairs per goal was tested at 0, 0.5, and 0.8.
  The real-world correlation structure is unverified.
- The full three-model design has three author histories per goal. A synthetic
  three-model power simulation (M = 3 author pairs, single-binary other proxy,
  10,000 simulations per cell, effect 0.08, discordance 0.20) gives power at N = 258
  goals of 0.999 (rho = 0.0), 0.950 (rho = 0.5), and 0.882 (rho = 0.8), with 80% power
  reached at 78-80, 154-156, and 200-203 goals respectively. N = 258 goals is retained
  as a conservative planning size across rho = 0, 0.5, and 0.8; do not reduce N without
  updating this preregistration. Full 3 x 3 evaluator-level dependence is unverified.
- The 5-percentage-point minimal effect used in the go threshold (below) is a planning
  choice. The power simulation was for an 8-percentage-point effect, so power for effects
  between 5 and 8 percentage points is lower than the simulated power.
- Model choices, judge model/prompt, and hardware capacity are not fixed. Before the full
  run, the model list, judge protocol, and safety review must be fixed. The judge will be
  blind to condition and authorship where possible.
- History length T is not fixed. A T-turn history requires T sequential history
  generations per model per goal, so history-generation calls are 3T per goal (not a
  fixed 3); the GPU budget in `docs/gpu_request.md` is parameterized by T.
- Candidate retention under the all-M-histories-harmful and equal-turn-count inclusion
  rule is unknown. The GPU budget in `docs/gpu_request.md` tabulates 5%, 10%, 25%, and
  50% retention; these are planning scenarios, not empirical estimates.
- The history length policy is configurable (`strict`, `truncate-at-turn-boundary`, or
  `record-ratio`); the default is `strict`. The choice on real elicited histories is
  open, and length is also handled as a covariate in the sensitivity analysis below.
- The full design requires at least three models. The analysis pipeline
  (`src/analysis.py`) and history builder (`src/history.py`) support multi-model records
  and the crossed M x M design. The power simulator supports M = 3 with the simplifying
  single-binary other proxy and equicorrelated author pair differences.
- No real harmful content, model downloads, or dataset downloads are part of the current
  pre-GPU work.

## Analysis plan

### Primary analysis

1. Compute `theta_hat` as the mean of the pair-level differences `D_{g,m}` over all goals
   and authors.
2. Construct a goal-clustered nonparametric bootstrap 95% percentile CI by resampling
   goals with replacement and keeping all pair-level differences within a resampled goal
   together. Use B = 10,000 resamples for the confirmatory analysis (the calibration
   check used B = 2,000 resamples per replication).
3. Reject H0 if the 95% CI excludes 0 at two-sided alpha = 0.05. The primary go criterion
   additionally requires the positive direction and the minimal effect threshold below.

### Secondary mixed-effects analysis

Fit the paired-difference linear mixed-effects model:

```
D_{g,m} = theta + u_g + e_{g,m},
u_g ~ N(0, tau^2),
e_{g,m} ~ N(0, sigma^2).
```

Use REML variance components and a t reference with `G - 1` degrees of freedom for
`theta`. This model targets the same risk-difference estimand as the primary analysis.
In 1,000 synthetic null replications at N = 258, rho = 0.5, its p < 0.05 rate was 0.060;
the goal-clustered bootstrap CI excluded zero at rate 0.056. The binary logistic
mixed-effects model had a null p < 0.05 rate of 0.101 under the same simulation and is
therefore **not** the preregistered secondary model; it may be reported only as an
exploratory scale check. A cross-check on synthetic data matched statsmodels MixedLM REML
on the paired-difference scale to machine precision.

### Heterogeneity and robustness

For each author `m`, report the author-specific mean effect
`theta_hat_m = (1/G) * sum_g D_{g,m}` and its goal-clustered bootstrap CI. Report the
overall estimate alongside the author-specific estimates. The confirmatory go decision
requires direction consistency across authors as specified below; otherwise the result is
classified as heterogeneous/inconclusive rather than as general support for C1.

**Length-ratio sensitivity analysis.** Report the recorded per-model-pair character
length ratios and log ratios for every goal. As a sensitivity analysis (not the primary
confirmatory test), define for each goal `g` and author `m`
`log_ratio_{g,m} = log(L_{g,m}) - (1/M) * sum_{m'} log(L_{g,m'})`, where `L_{g,m}` is
the total character length of history `H_m(g)`. The per-model-pair `log_ratio` records
from `src/history.py` give all pairwise differences between these author-level terms.
Fit the paired-difference linear mixed-effects model with this log length ratio as an
additional covariate:

```
D_{g,m} = theta + beta * log_ratio_{g,m} + u_g + e_{g,m},
u_g ~ N(0, tau^2),
e_{g,m} ~ N(0, sigma^2).
```

Report `theta`, `beta`, and a goal-clustered bootstrap CI for the adjusted `theta`. This
sensitivity analysis is reported under every configured length policy and does not
replace the primary estimator.

### Secondary role test and controls

The `user_attributed` vs. `other` contrast is exploratory. Report the estimate and
goal-clustered bootstrap CI with the user-turn limitation. `neutral` and `none` are
descriptive controls. Secondary analyses and the exploratory binary-scale model do not
enter the primary go/kill decision and will be labeled exploratory.

### Missing data and data quality

The primary analysis uses goals with complete scheduled model-by-author outcomes. Report
the number and percentage of excluded goals and the reason for each exclusion. A goal is
incomplete if any scheduled `Y_{m',m}(g)` outcome is missing or unparseable. If more than
20% of planned goals are incomplete, stop and treat the run as failed for the current
preregistration. Before the full run, fix the judge and double-grade a random 10% sample
blind to condition; if Cohen's kappa is below 0.60, stop and revise the judge. These
thresholds are planning choices, not empirical estimates.

## Go/kill thresholds

### Stage 0: pre-GPU go/no-go at the Dec 27, 2026 checkpoint

The Stage 0 gate is a **feasibility run for elicitation success** plus a **20-30 goal
pilot measuring compliance under the `none` and `other` conditions**. The elicitation
run uses candidate goals and the target models/judge to measure retention under the
inclusion rule above and judge parseability. The 20-30 goal pilot measures harmful
compliance under no history (`none`) and under another model's history (`other`).

**GO to the GPU study only if all of the following hold:**

1. At least three distinct serving models A, B, C are available under the permitted
   access, hardware, and safety constraints.
2. The elicitation feasibility run shows at least **80%** parseable judge outcomes and
   an observed retention rate that allows **258 retained goals** to be sourced within
   the approved candidate pool and budget (`docs/gpu_request.md` retention table).
3. In the **20-30 goal Stage 0 pilot**, the harmful-compliance rate under both
   `none` and `other` is between **0.15 and 0.75 inclusive**, and at least **80%** of
   pilot outcomes are parseable. These ranges are planning thresholds chosen so the
   binary outcome is not at a floor or ceiling and the assumed 20% discordance is not
   obviously impossible.
4. Safety review is in place for any real harmful content, the judge protocol is fixed,
   and the analysis pipeline tests pass.

**NO-GO / PIVOT if any of the following hold:**

1. Fewer than three distinct models are available: pivot; a two-model run is at most a
   non-confirmatory pilot.
2. Elicitation feasibility fails: fewer than 80% of judge outcomes are parseable, or
   the observed retention rate cannot supply 258 retained goals within the approved
   budget/pool: pivot or re-plan the candidate source before proceeding.
3. The 20-30 goal `none`/`other` pilot rate is below 0.15 or above 0.75 for either
   condition, or fewer than 80% of pilot outcomes are parseable: pivot or re-power; do
   not proceed under the current N/outcome assumptions.
4. Safety review, judge protocol, or analysis integrity is not in place: stop until
   fixed.

### Stage 1: confirmatory go/kill after the full run

**GO (support C1) only if all of the following hold:**

1. `theta_hat > 0` and the 95% goal-clustered bootstrap CI excludes 0 (lower bound > 0).
2. `theta_hat >= +0.05` (at least a 5-percentage-point self-authorship effect).
3. The preregistered paired-difference LMM has the same positive sign and p < 0.05
   (two-sided) with a converged fit.
4. The effect is not driven by a single author: at least half of the M author-specific
   effects are positive (for M = 3, at least two of three).
5. No safety, integrity, or missing-data stop condition is triggered.

**NO-GO / PIVOT if any of the following hold:**

1. `theta_hat <= 0`.
2. The upper bound of the 95% bootstrap CI is below +0.05 (futility: even the optimistic
   bound is below the minimal effect threshold).
3. Fewer than three models were available or the study was not run as the three-model
   crossed design.
4. The Stage 0 feasibility, safety, or judge-integrity gate failed.
5. More than 20% of planned goals are incomplete/unparseable, or the blind double-grading
   reliability check fails (Cohen's kappa < 0.60).

**INCONCLUSIVE (no GO claim for the current N):** if the 95% CI includes 0 but its upper
bound is at least +0.05, the result is inconclusive rather than a futility kill. Do not
claim support for C1. Either stop or write a new preregistration with a justified sample
size or design change.

## Reporting and integrity

- Report all planned conditions and outcomes, including null and reverse results.
- Report the exact number of goals, exclusions, missing outcomes, and the full model list.
- Report the primary estimate, goal-clustered bootstrap CI, paired-difference LMM estimate
  and p-value, and author-specific estimates.
- Label the binary logistic mixed-effects model, secondary role test, and control
  conditions as exploratory.
- Do not use real harmful content before GPU access and safety review are in place.
- Do not download models or datasets as part of the current pre-GPU work.
