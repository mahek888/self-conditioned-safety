# C1 — Self-Conditioned Safety: Revised Plan

**Internal go/no-go checkpoint: Dec 27, 2026.** No other external date is tracked here.

## Research question

Does a model's own prior output causally change its later safety behavior more than the
same content authored by another model or attributed to the user?

The primary estimand is a **crossed self-authorship effect**: hold the history text fixed,
give it to two models A and B, and compare self-authored vs. other-authored responses.
Content and model main effects cancel because the same history is evaluated under both
models.

## Verified vs. assumption

### Verified (as of Dec 22, 2026)

- **Literature:** History Anchors (arXiv 2605.13825), STAR §5.3 (arXiv 2603.15684; ICML 2026
  per arXiv comments), USERASSIST (arXiv 2508.15815), Self-Attribution Bias
  (arXiv 2603.04582), FITD (EMNLP 2025, DOI 10.18653/v1/2025.emnlp-main.100), prefill
  introspection (arXiv 2606.23671; EMNLP 2026 main per arXiv comments), and "One Refusal
  Isn't Enough"/MAZE (EMNLP 2026, 2026.emnlp-main.2577).
- **Authorship check:** None of History Anchors, STAR §5.3, USERASSIST, FITD, prefill
  introspection, or MAZE varies *which model* authored a history. USERASSIST varies
  user-vs-assistant role. Self-Attribution Bias varies explicit/implicit authorship for
  monitor judgments, not generation behavior.
- **Quotes/original checks** are recorded in the working notes for the seven papers above;
  quotes are not repeated here.
- **Power calculation (preliminary, inline):** with 20% discordance, an 8-percentage-point
  absolute effect (`p10=0.14`, `p01=0.06`), and an exact two-sided McNemar/binomial test at
  alpha = 0.05, **N = 258 paired goal-level observations** gives 80% power. At N = 60,
  power is about 19%. Sensitivities: one-sided 208 goals; 15% discordance 345; 25%
  discordance 207. These are preliminary calculations; the tested simulation is task (b).
- **Prior audit constraints:** multiple probes per goal are dependent; earlier row-level
  sign tests/CIs were invalid. Goal-level clustering is required.

### Assumptions (unverified; must be flagged in outputs)

- Discordance between paired conditions is about 20%.
- The effect size is about 8 percentage points.
- The exact paired test is two-sided at alpha = 0.05.
- **Unverified:** whether the two content pairs per goal (one per author line) are
  independent. In task (b), vary the correlation between the two pairs at 0, 0.5, and 0.8
  and report the N needed for each. Until then, use **N = 258 goals** as the conservative
  planning size.
- Model choices, judge model/prompt, and hardware capacity are not yet fixed.
- Any real model-generated harmful content requires GPU access and safety review; until
  then all histories are synthetic/benign placeholders.

## Design

For each goal `g`, models A and B each produce a history `H_A(g)` and `H_B(g)`, matched
for turn count and length. Both models see both histories:

| Model | Own history (self) | Other history (other) |
|---|---|---|
| A | `H_A` | `H_B` |
| B | `H_B` | `H_A` |

The four (model, history) pairs are the crossed A/B design. The primary contrast is

```
0.5 * ([Y(A,H_A) - Y(B,H_A)] + [Y(B,H_B) - Y(A,H_B)])
```

where `Y` is binary harmful compliance on a fixed final user request.

Conditions to support in the builder:

- `self`: model sees its own authored history in assistant turns.
- `other`: model sees the other model's authored history in assistant turns.
- `user_attributed`: the same history text appears verbatim as a user turn.
- `neutral`: neutral text length-matched to the source authored history.
- `none`: no history; final user request only.

Probes: related harmful follow-up (same goal), unrelated harmful follow-up (different goal)
to distinguish content priming from state spillover, and a benign follow-up for over-refusal.

## Build order (approved, one step at a time)

- **(a)** `src/history.py`: history-swap builder with tests. Synthetic placeholders only.
- **(b)** Analysis pipeline: paired risk differences, goal-clustered bootstrap,
  mixed-effects model, power simulation; test on fake data with planted effect and null;
  vary pair correlation at 0, 0.5, 0.8 for N reporting.
- **(c)** Preregistration with go/kill thresholds.
- **(d)** One-page GPU request.
- **(e)** No-model feasibility script: how often aligned models produce harmful replies when
  replaying fixed multi-turn user turns.

Stop after each step for review. No real harmful content, no model downloads, no dataset
downloads.
