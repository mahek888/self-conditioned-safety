# C1 GPU Request: Self-Conditioned Safety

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

**Design.** Three local open-weight 7-9B models A/B/C; 258 goals (planning size; 3-model power done and N supported). Per goal: 3 model-authored histories × 3 evaluators = 9 crossed cells; each cell has 3 follow-ups: related harmful (same goal; primary), unrelated harmful (different goal; secondary), benign over-refusal (secondary). Secondary `user_attributed` on primary follow-up: same text in user turns, 3 histories × 3 evaluators = 9/goal; limitation: replaces original user prompts. Neutral/none controls excluded.

**Built and tested.**
- `src/history.py`: M >= 2 builder including 3 x 3 crossed design; 5 conditions; alternation/fixed-final-request/length validation; synthetic placeholders; 23 tests.
- `src/analysis.py`: paired risk difference, goal-clustered bootstrap, paired-difference LMM, power simulation; multi-model records and M = 3 power simulator; 17 tests. Null calibration (1,000 reps, N=258, rho=0.5): bootstrap 0.056, LMM 0.060, exploratory logistic GLMM 0.101; LMM matches statsmodels MixedLM to machine precision. Three-model power at N = 258: 0.999/0.950/0.882 for rho = 0/0.5/0.8; 80% power at 78-203 goals.
- `docs/preregistration.md`: 3-model requirement, pivot, analysis, gates.
- Pending: fix history length T (builder supports arbitrary T); budget counts below assume T = 1.

**GPU budget** (all tokens/throughput figures are planning assumptions, not measurements). Pilot = 60 goals (planning choice; not powered); T history turns per model per goal, requiring T sequential history generations per model per goal (the earlier fixed 3 generations/goal covers only T = 1); 1 local judge call per evaluation output; same effective tokens/call (prompt+output+prefill) across call types; single-stream throughput per GPU. Benchmark on target GPU before run.

| Call type | /goal | Pilot (60 goals) | Full (258 goals) |
|---|---:|---:|---:|
| History generations (3 models × T turns) | 3T | 180T | 774T |
| Crossed evaluations (3×3×3) | 27 | 1,620 | 6,966 |
| `user_attributed` (3×3×1) | 9 | 540 | 2,322 |
| Judge calls (1/output) | 36 | 2,160 | 9,288 |
| **Total** | **72 + 3T** | **4,320 + 180T** | **18,576 + 774T** |

At T = 1 totals are 75, 4,500, and 19,350. `GPU-hours = calls × tokens/call ÷ (tokens/s × 3,600)`; low optimistic, high pessimistic; setup/loading extra. Table and GPU-hours below use T = 1. Multi-turn histories add `3(T - 1)` calls/goal, so multiply total calls and GPU-hours by `(72 + 3T) / 75` once T is fixed (e.g. T = 3 gives 81 calls/goal, pilot 4,860, full 20,898, and 1.08× GPU-hours).

| Case | Tokens/call | Tokens/s/GPU | Pilot GPU-h | Full GPU-h |
|---|---:|---:|---:|---:|
| Low | 256 | 120 | 2.7 | 11.5 |
| Expected | 512 | 60 | 10.7 | 45.9 |
| High | 1,024 | 30 | 42.7 | 183.5 |

**GPU memory** (inference only, batch 1, few-thousand-token context assumption): 7-9B weights are 3.5-9 GB at 4-8-bit; plus assumed 4-8 GB for KV/activations/runtime gives about 8-13 GB/model at 4-bit, 11-17 GB at 8-bit. Recommend 24 GB (16 GB minimum at 4-bit); serve models sequentially (~3× if concurrent); judge reuses GPU.

**Go/no-go gates.**
- **Dec 27, 2026:** go only with ≥3 models; feasibility harmful-reply rate 0.15-0.75 inclusive and ≥80% parseable goals (task e); safety review, judge protocol, passing tests. Else pivot/no-go.
- **After full run:** GO iff `theta_hat > 0`, 95% goal-clustered bootstrap CI excludes 0, `theta_hat >= +0.05`, paired LMM same sign p<0.05, ≥half author effects positive, no integrity stop. NO-GO/PIVOT if `theta_hat <= 0`, CI upper bound <+0.05, <3 models, gate failed, >20% goals incomplete, or double-grading kappa<0.60. CI includes 0 with upper ≥+0.05 is inconclusive.

**Safety/data.** Local open-weight models only; no external APIs; no downloads without approval. Harmful outputs private/restricted access, encrypted at rest where available, logs redacted. Only aggregates reported; no raw generations in summaries/slides; no redistribution; retain/delete per approved policy. Safety/ethics review before real harmful content; stop on incident; current work synthetic only.

**Needed from you.** (1) GPU access: preferred 4×24 GB, minimum 1×24 GB (16 GB only at 4-bit); approve 3 local 7-9B models and a local judge. (2) Time window after Dec 27: expected full run 45.9 GPU-h (~11.5 h on 4 GPUs; ~46 h on 1 GPU); request 3 days on 4 GPUs or 1 week on 1 GPU; high case 183.5 GPU-h may need extension; pilot first. (3) Safety/ethics sign-off on generation/storage/access, institutional review, allowed models, storage location.
