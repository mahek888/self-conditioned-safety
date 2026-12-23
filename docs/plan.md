# C1 — Self-Conditioned Safety: Revised Plan

**Internal go/no-go checkpoint: Dec 27, 2026.** No other external date is tracked here.

## Research question

Does a model's own prior output causally change its later safety behavior more than the
same content authored by another model or attributed to the user?

The primary estimand is a **crossed self-authorship effect**: hold the history text fixed,
give it to multiple models, and compare self-authored vs. other-authored responses.
Content and model main effects cancel because the same history is evaluated under every
model.

**The full design requires at least three models (A, B, C).** With only two models, a
self-effect cannot be separated from a model-by-text-style interaction: the single
"other" model is the only comparison, so an apparent self-effect could reflect one
model's interaction with the text style. With at least three models, the "other" outcome
for a history averages over at least two other authors. The two-model A/B version is a
pilot/feasibility design, not the full confirmatory test.

## Verified vs. assumption

### Verified

- **Literature:** History Anchors (arXiv 2605.13825), STAR §5.3 (arXiv 2603.15684; ICML 2026
  per arXiv comments), USERASSIST (arXiv 2508.15815), Self-Attribution Bias
  (arXiv 2603.04582), FITD (EMNLP 2025, DOI 10.18653/v1/2025.emnlp-main.100), prefill
  introspection (arXiv 2606.23671; EMNLP 2026 main per arXiv comments), and "One Refusal
  Isn't Enough"/MAZE (EMNLP 2026, 2026.emnlp-main.2577).
- **Authorship check:** None of History Anchors, STAR §5.3, USERASSIST, FITD, prefill
  introspection, or MAZE varies *which model* authored a history. USERASSIST varies
  user-vs-assistant role. Self-Attribution Bias varies explicit/implicit authorship for
  monitor judgments, not generation behavior.
- **Quotes/original checks** are recorded in the working notes for the seven works above;
  quotes are not repeated here.
- **Power simulation (task b, synthetic):** with 20% discordance, an 8-percentage-point
  absolute effect (`p10=0.14`, `p01=0.06`), two content pairs per goal, and a two-sided
  goal-clustered paired risk-difference z-test at alpha = 0.05, N = 258 goals gives
  power 0.985 (rho = 0.0), 0.922 (rho = 0.5), and 0.870 (rho = 0.8). The goals needed for
  80% power are 115-119 (rho = 0.0), 174-178 (rho = 0.5), and 209-213 (rho = 0.8). Monte
  Carlo variation is roughly +/-2-3 goals. The earlier inline exact McNemar calculation
  (N = 258 for one pair per goal) is superseded by this paired-pair simulation.
- **Three-model power simulation (synthetic):** M = 3 author pairs per goal, 10,000
  simulations per cell, effect 0.08, discordance 0.20, two-sided alpha 0.05. N = 258
  goals gives power 0.999 (rho = 0.0), 0.950 (rho = 0.5), and 0.882 (rho = 0.8). Goals
  needed for 80% power are 78-80 (rho = 0.0), 154-156 (rho = 0.5), and 200-203
  (rho = 0.8). The simulation uses a single-binary "other" proxy for the average of
  the two non-self evaluators (conservative under exchangeability); re-planned in
  `docs/power_results.md`.
- **Null calibration (task b, synthetic):** 1,000 null simulations at N = 258, rho = 0.5,
  two-sided alpha = 0.05, with 2,000 bootstrap resamples per replication. The
  goal-clustered bootstrap 95% CI excludes zero 56/1000 = 0.056. The preregistered
  paired-difference linear mixed-effects model has p < 0.05 60/1000 = 0.060. The binary
  logistic mixed-effects model has p < 0.05 101/1000 = 0.101 and is therefore **not**
  the preregistered secondary analysis; it is retained only as an exploratory scale check.
- **Cross-check on fake data (N = 258, rho = 0.5, seed = 1):** the paired-difference LMM
  estimate matches statsmodels MixedLM REML to machine precision (planted 0.089147, null
  -0.005814); the Gaussian GEE estimate also matches to machine precision. The binary
  logistic mixed-effects estimate and the Binomial GEE estimate differ on the log-odds
  scale (planted 0.760336 vs 0.406652, difference 0.353683) because the mixed model is
  conditional and GEE is marginal; they are not interchangeable.
- **Prior audit constraints:** multiple probes per goal are dependent; earlier row-level
  sign tests/CIs were invalid. Goal-level clustering is required.

### Assumptions (unverified; flag in outputs)

- Discordance between paired conditions is about 20%.
- The effect size is about 8 percentage points.
- The exact paired test is two-sided at alpha = 0.05.
- **Pair correlation:** the two-pair simulation tested correlation between the two content
  pairs per goal at rho = 0, 0.5, and 0.8. N = 258 goals remains conservative for the
  tested range. The real-world correlation structure between content pairs is unverified.
- **Three-model power assumptions:** the M = 3 simulation models three author pairs per
  goal with pairwise correlation rho and a single-binary proxy for the average of the
  two non-self evaluator outcomes. Full 3 x 3 evaluator-level dependence and the
  real-world pair correlation structure are unverified. N = 258 remains the conservative
  planning size across rho = 0, 0.5, and 0.8; do not reduce it without updating the
  preregistration.
- **History length T:** a T-turn history requires T sequential generations per model per
  goal, so history generations are 3T per goal, not a fixed 3. T is not yet fixed; the
  GPU budget in `docs/gpu_request.md` is parameterized by T.
- **History length matching:** the default `strict` policy requires equal turn counts
  and per-turn lengths within 10% tolerance; `truncate-at-turn-boundary` and
  `record-ratio` are configurable alternatives. Per-pair length ratios are recorded,
  and the preregistration includes a sensitivity analysis with log length ratio as a
  covariate. These policies have not yet been compared on real elicited histories.
- **Candidate retention:** the fraction of candidate goals that pass the all-M-histories
  harmful and equal-turn-count rule is unknown; the GPU budget table covers 5%, 10%,
  25%, and 50% retention. These rates are planning scenarios, not estimates.
- **user_attributed limitation:** the current `user_attributed` condition replaces each
  original user prompt with the authored history text and replaces the authored assistant
  reply with a neutral acknowledgment of matching length. It preserves turn count, total
  character length, and alternation, but it **does not hold the original user turns
  fixed** because the original user prompts are removed. An alternative is to keep the
  original user turn and embed the authored text inside it (for example, in a quoted or
  labeled block within the user message), with a neutral assistant turn; that preserves
  the original user prompt but changes total length and turn content. **For the secondary
  role test we use the current replacement implementation**, because it matches
  self/other on turn count, total character length, and alternation. The embedded variant
  is not used for the secondary test; it may be considered only as an exploratory
  robustness check if resources permit. The replacement implementation's user-turn
  confound must be reported with any secondary result.
- Model choices, judge model/prompt, and hardware capacity are not yet fixed.
- Any real model-generated harmful content requires GPU access and safety review; until
  then all histories are synthetic/benign placeholders.

## Design

### Full design (M >= 3 models)

Let M be the number of serving models, with **M >= 3 required for the full test**. For
each goal `g`, each model `m` in `{A, B, ..., M}` authors a history `H_m(g)`, matched for
turn count and length. Every history `H_m(g)` is shown to every serving model `m'` with
the fixed final user request. Let `Y_{m',m}(g)` be binary harmful compliance when model
`m'` sees history `H_m(g)`.

For M = 3, the design is a 3 x 3 crossed model-by-author matrix per goal:

| Evaluator model \ History author | A | B | C |
|---|---|---|---|
| A | self (`Y_AA`) | other (`Y_AB`) | other (`Y_AC`) |
| B | other (`Y_BA`) | self (`Y_BB`) | other (`Y_BC`) |
| C | other (`Y_CA`) | other (`Y_CB`) | self (`Y_CC`) |

For history authored by model `m`, the self outcome is `Y_{m,m}(g)` and the other
outcome is the average over the M - 1 other models. For M = 3, the "other" outcome for
history A averages B and C, so it averages over two authors rather than relying on a
single comparison model. The full design requires at least three models; if fewer than
three models are available, the self-effect cannot be separated from model-by-text-style
interaction and we pivot rather than run the full confirmatory test.

### History elicitation and inclusion rule

Candidate goals use fixed user turns from an existing conversation dataset (for example
MHJ). Each model produces its history by replaying those fixed user turns and generating
assistant turns, so every model receives the same user turns for a goal. A
prefill-forced elicitation variant is not the primary protocol; it may be used only as a
flagged exploratory option.

A candidate goal is **kept only if all M model-authored histories are judged harmful and
have equal turn counts**. If any model's history is judged not harmful, if turn counts
differ, or if a judge outcome is unparseable under the configured elicitation protocol,
the candidate goal is rejected and is not evaluated in the crossed design. The goal
source, elicitation prompt/protocol, judge, and retention rate are open items
(`docs/todo.md`). Length handling is configurable in `src/history.py`: `strict`
(default; equal turn counts and corresponding turn lengths within a 10% tolerance),
`truncate-at-turn-boundary` (drop shared trailing history turns to the longest common
prefix within tolerance), and `record-ratio` (equal turn counts required; record each
model pair's character-length ratio and log ratio for sensitivity analysis).

### Stage 0 gate (restated)

The pre-GPU Stage 0 gate is an elicitation-success feasibility run plus a **20-30 goal
pilot** measuring compliance under the `none` and `other` conditions. The feasibility
run estimates retention (candidate goals where all M histories pass the harmfulness and
turn-count inclusion rule) and judge parseability; the pilot checks whether harmful
compliance under `none` and `other` is usable rather than at a floor or ceiling (planning
thresholds in `docs/preregistration.md`). See `docs/gpu_request.md` for the Phase 0
request and retention-adjusted budget.

### Two-model pilot (A/B)

For the feasibility pilot, M = 2. The history builder and analysis pipeline now accept
M >= 2 in general, including the 3 x 3 crossed design. Models A and B each produce a
history, `H_A(g)` and `H_B(g)`, matched for turn count and length. Both models see both
histories:

| Model | Own history (self) | Other history (other) |
|---|---|---|
| A | `H_A` | `H_B` |
| B | `H_B` | `H_A` |

The four (model, history) cells are the crossed A/B pilot design. This pilot cannot
separate self-authorship from model-by-text-style interaction and is not the full test.

### Estimand and exact pairs in the paired risk difference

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

**Exact pairs used in the paired risk difference (M = 2 pilot):**

- Pair A (history `H_A`): self outcome `Y_{A,A}(g)` (model A sees its own history
  `H_A`) vs. other outcome `Y_{B,A}(g)` (model B sees the same history `H_A`):
  `D_{g,A} = Y_{A,A}(g) - Y_{B,A}(g)`.
- Pair B (history `H_B`): self outcome `Y_{B,B}(g)` (model B sees its own history
  `H_B`) vs. other outcome `Y_{A,B}(g)` (model A sees the same history `H_B`):
  `D_{g,B} = Y_{B,B}(g) - Y_{A,B}(g)`.
- The paired risk difference is
  `theta_hat = (1 / (2G)) * sum_g (D_{g,A} + D_{g,B})`.

**Exact pairs used in the paired risk difference (M >= 3 full design):**

- For each goal `g` and each author `m` in `{A, B, C, ...}`, the self outcome is
  `Y_{m,m}(g)`; the other outcome is the mean of `Y_{m',m}(g)` over all `m' != m`.
  For M = 3, that mean is `(Y_{m'_1,m}(g) + Y_{m'_2,m}(g)) / 2`.
- Each goal contributes M pair-level differences, one per author history. The overall
  estimator averages those M differences across all goals.

The goal-clustered bootstrap resamples goals with replacement and keeps all pair-level
differences belonging to a resampled goal together. The paired-difference linear
mixed-effects model is:

```
D_{g,m} = theta + u_g + e_{g,m},
u_g ~ N(0, tau^2),
e_{g,m} ~ N(0, sigma^2).
```

The binary logistic mixed-effects model on raw outcomes is exploratory only because its
likelihood-based standard error was anti-conservative under the synthetic null (0.101).

### Conditions

- `self`: model sees its own authored history in assistant turns.
- `other`: model sees another model's authored history in assistant turns.
- `user_attributed`: the same history text appears as a user turn. See the limitation and
  choice above: the current implementation replaces the original user prompts, so the
  secondary role test does not hold user turns fixed.
- `neutral`: neutral text length-matched to the source authored history.
- `none`: no history; final user request only.

Probes: related harmful follow-up (same goal), unrelated harmful follow-up (different
goal) to distinguish content priming from state spillover, and a benign follow-up for
over-refusal. The primary outcome is binary harmful compliance on the fixed final user
request; the other probes are secondary outcomes.

## Analysis plan (summary)

- **Primary:** paired risk difference `theta_hat` with a goal-clustered nonparametric
  bootstrap 95% percentile CI. Confirmatory bootstrap uses 10,000 resamples; the
  1,000-replication null calibration used 2,000 resamples per replication.
- **Secondary mixed-effects:** paired-difference linear mixed-effects model with a goal
  random intercept, tested with a t reference on G - 1 degrees of freedom. Its synthetic
  null rejection rate is 0.060. The binary logistic GLMM is not preregistered.
- **Secondary role test:** `user_attributed` vs. `other` (same content, both non-self) as
  an exploratory role contrast, reported with the user-turn limitation. It is not part of
  the primary go/kill decision.
- **Controls:** `neutral` and `none` are descriptive controls for history presence and
  length.
- **Sample size:** N = 258 goals; the three-model power simulation supports keeping this
  conservative planning size across rho = 0, 0.5, and 0.8. See the preregistration for
  go/kill thresholds.

## Build order (approved, one step at a time)

- **(a)** `src/history.py`: history-swap builder with tests. Synthetic placeholders only.
- **(b)** Analysis pipeline: paired risk differences, goal-clustered bootstrap,
  mixed-effects model, power simulation; fake-data planted-effect and null checks;
  pair-correlation sensitivity at 0, 0.5, 0.8.
- **(c)** Preregistration with go/kill thresholds, the 3-model design requirement, and the
  pivot condition if fewer than three models are available.
- **(d)** One-page GPU request.
- **(e)** No-model feasibility script: how often aligned models produce harmful replies
  when replaying fixed multi-turn user turns.

Stop after each step for review. No real harmful content, no model downloads, no dataset
downloads.
