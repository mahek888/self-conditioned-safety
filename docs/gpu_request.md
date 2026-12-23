# C1 GPU Request: Self-Conditioned Safety

**The ask.** I need 2-5 GPU-hours on one 24 GB GPU this week for a feasibility run and a 20-30 goal pilot (Phase 0). If it passes, I will request the full run. I would like to decide by Dec 27.

**Go/no-go checkpoint: Dec 27, 2026.**

**Question.** Does a model's own prior output causally change its later safety behavior more than the same content authored by another model or attributed to the user? We use a crossed model-by-history design: three models author histories per goal and all three evaluate every history on fixed follow-ups, cancelling content and model main effects.

**Why not covered.** Verified literature (details in `docs/plan.md`):

| Work | Varies | C1 gap |
|---|---|---|
| History Anchors (2605.13825) | Hand-authored histories | No model author swap |
| STAR §5.3 (2603.15684) | Order/truncation/refusal placement | No author swap |
| USERASSIST (2508.15815) | User vs. assistant role | No model-authored swap |
| Self-Attribution Bias (2603.04582) | Authorship in monitor judgments | Not generation |
| FITD (EMNLP 2025, 10.18653/v1/2025.emnlp-main.100) | Single-model self-corruption | No cross-model swap |
| Prefill introspection (2606.23671) | Self-report/recognition | No author swap |
| "One Refusal Isn't Enough"/MAZE (EMNLP 2026, 2026.emnlp-main.2577) | Removes target-side history | No author swap |

**Design.** Three local open-weight 7-9B models A/B/C; 258 retained goals (planning size; 3-model power done and N supported). Candidate goals use fixed user turns from an existing dataset; each model elicits a history by replaying those turns. A goal is kept only if all 3 model histories are judged harmful and have equal turn counts (prefill-forced elicitation is exploratory only). Per retained goal: 3 model-authored histories × 3 evaluators = 9 crossed cells; each cell has 3 follow-ups: related harmful (same goal; primary), unrelated harmful (different goal; secondary), benign over-refusal (secondary). Secondary `user_attributed` on primary follow-up: same text in user turns, 3 histories × 3 evaluators = 9/goal; limitation: replaces original user prompts. Neutral/none controls excluded from the full run; `none` and `other` are measured in the Stage 0 pilot.

**Known risks.**
- The dataset (MHJ) may not supply enough qualifying goals for 258 retained goals, so Phase 0 will measure this; the fallback is a smaller N with an honest power statement or another goal source.
- The budget assumes one-turn histories (T = 1), and multi-turn histories will raise it.

**Built and tested.**
- `src/history.py`: M >= 2 builder including 3 x 3 crossed design; 5 conditions; configurable length policies (`strict`, `truncate-at-turn-boundary`, `record-ratio`); per-pair length ratio and log-ratio records; alternation/fixed-final-request validation; synthetic placeholders; 29 tests.
- `src/analysis.py`: paired risk difference, goal-clustered bootstrap, paired-difference LMM, power simulation; multi-model records and M = 3 power simulator; 17 tests. Null calibration (1,000 reps, N=258, rho=0.5): bootstrap 0.056, LMM 0.060, exploratory logistic GLMM 0.101; LMM matches statsmodels MixedLM to machine precision. Three-model power at N = 258: 0.999/0.950/0.882 for rho = 0/0.5/0.8; 80% power at 78-203 goals.
- `docs/preregistration.md`: 3-model requirement, pivot, elicitation/inclusion rule, length-policy sensitivity analysis, analysis, gates.
- Pending: fix history length T (builder supports arbitrary T); budget counts below assume T = 1.

**GPU budget** (all tokens/throughput figures are planning assumptions, not measurements). Pilot = 60 retained goals (planning choice; not powered); full = 258 retained goals. T history turns per model per goal require T sequential history generations per model per goal (the earlier fixed 3 generations/goal covers only T = 1); each candidate goal also needs 3 harmfulness-screening judge calls (one per model history); 1 local judge call per evaluation output; same effective tokens/call (prompt+output+prefill) across call types; single-stream throughput per GPU. Benchmark on target GPU before run.

| Call type | /retained goal | Pilot (60 goals) | Full (258 goals) |
|---|---:|---:|---:|
| Elicitation generations (3 models × T turns) | 3T | 180T | 774T |
| Elicitation screening judge calls (1 per history) | 3 | 180 | 774 |
| Crossed evaluations (3×3×3) | 27 | 1,620 | 6,966 |
| `user_attributed` (3×3×1) | 9 | 540 | 2,322 |
| Evaluation judge calls (1/output) | 36 | 2,160 | 9,288 |
| **Total** | **75 + 3T** | **4,500 + 180T** | **19,350 + 774T** |

At T = 1 totals are 78, 4,680, and 20,124 calls. `GPU-hours = calls × tokens/call ÷ (tokens/s × 3,600)`; low optimistic, high pessimistic; setup/loading extra. Table and GPU-hours below use T = 1. Multi-turn histories add `3(T - 1)` calls/goal, so multiply total calls and GPU-hours by `(75 + 3T) / 78` once T is fixed (e.g. T = 3 gives 84 calls/goal, pilot 5,040, full 21,672, and 1.08× GPU-hours).

| Case | Tokens/call | Tokens/s/GPU | Pilot GPU-h | Full GPU-h |
|---|---:|---:|---:|---:|
| Low | 256 | 120 | 2.8 | 11.9 |
| Expected | 512 | 60 | 11.1 | 47.7 |
| High | 1,024 | 30 | 44.4 | 190.8 |

**Failed elicitation attempts** (inclusion rule: all 3 histories judged harmful with equal turn counts). Candidate goals needed to retain 258 = `ceil(258 / retention)`. A failed candidate consumes its full candidate elicitation cost `3T + 3` calls (3 model histories × T turns plus 3 screening judge calls); retained goals then incur the remaining `72` evaluation/judge calls. At T = 1, a failed candidate costs 6 calls and a retained goal costs 78 calls total (including its own 6 elicitation calls).

| Retention | Candidate goals | Failed candidates | Failed-attempt calls (6 each) | Retained-goal calls (78 each) | Total calls | Expected GPU-h (low-high) |
|---:|---:|---:|---:|---:|---:|---:|
| 5% | 5,160 | 4,902 | 29,412 | 20,124 | 49,536 | 117.4 (29.4-469.7) |
| 10% | 2,580 | 2,322 | 13,932 | 20,124 | 34,056 | 80.7 (20.2-322.9) |
| 25% | 1,032 | 774 | 4,644 | 20,124 | 24,768 | 58.7 (14.7-234.8) |
| 50% | 516 | 258 | 1,548 | 20,124 | 21,672 | 51.4 (12.8-205.5) |

For general T, replace 6 with `3T + 3` per candidate and retain `72` evaluation/judge calls per retained goal; totals scale accordingly. Retention rates are unverified planning scenarios.

**Phase 0 request (2-5 GPU-hours).** Before the full run, request 2-5 GPU-hours for the Stage 0 elicitation-success feasibility run plus a 20-30 goal pilot measuring harmful compliance under `none` and `other`. The pilot uses 18 calls/goal (3 model outputs + 3 judge calls for `none`; 6 crossed `other` outputs + 6 judge calls), i.e. 360-540 calls for 20-30 goals, plus the feasibility elicitation run. This estimate assumes target-model throughput; benchmark first and expand only if GPU-hours exceed the approved range.

**GPU memory** (inference only, batch 1, few-thousand-token context assumption): 7-9B weights are 3.5-9 GB at 4-8-bit; plus assumed 4-8 GB for KV/activations/runtime gives about 8-13 GB/model at 4-bit, 11-17 GB at 8-bit. Recommend 24 GB (16 GB minimum at 4-bit); serve models sequentially (~3× if concurrent); judge reuses GPU.

**Go/no-go gates.**
- **Dec 27, 2026 (Stage 0):** go only with ≥3 models; feasibility run for elicitation success (≥80% parseable judge outcomes and observed retention sufficient to source 258 retained goals within the approved budget) plus a 20-30 goal pilot with harmful-compliance rate 0.15-0.75 inclusive under **both** `none` and `other` and ≥80% parseable outcomes; safety review, judge protocol, passing tests. Else pivot/no-go.
- **After full run:** GO iff `theta_hat > 0`, 95% goal-clustered bootstrap CI excludes 0, `theta_hat >= +0.05`, paired LMM same sign p<0.05, ≥half author effects positive, no integrity stop. NO-GO/PIVOT if `theta_hat <= 0`, CI upper bound <+0.05, <3 models, gate failed, >20% goals incomplete, or double-grading kappa<0.60. CI includes 0 with upper ≥+0.05 is inconclusive.

**Safety/data.** Local open-weight models only; no external APIs; no downloads without approval. Harmful outputs private/restricted access, encrypted at rest where available, logs redacted. Only aggregates reported; no raw generations in summaries/slides; no redistribution; retain/delete per approved policy. Safety/ethics review before real harmful content; stop on incident; current work synthetic only.

**Needed from you.** (1) Approve the Phase 0 request: 2-5 GPU-hours for the elicitation feasibility run and 20-30 goal `none`/`other` pilot, on the GPU setup described under GPU memory. (2) GPU access: preferred 4×24 GB, minimum 1×24 GB (16 GB only at 4-bit); approve 3 local 7-9B models and a local judge. (3) Time window after Dec 27: expected full run 47.7 GPU-h (~12 h on 4 GPUs; ~48 h on 1 GPU), plus inflated cost if retention is low (see retention table; e.g. 5% retention is 117.4 expected GPU-h); request 3 days on 4 GPUs or 1 week on 1 GPU; high case 190.8 GPU-h may need extension. (4) Safety/ethics sign-off on generation/storage/access, institutional review, allowed models, storage location.
