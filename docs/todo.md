# Open items before a full run

All items must be resolved before starting the confirmatory run. No GPU work, data
download, or real harmful content yet.

- [ ] **History length T:** fix the number of history turns per model per goal. The
  builder supports arbitrary T and the GPU budget is parameterized by T (T = 1 baseline);
  history generations are 3T per goal.
- [ ] **Models:** select at least three distinct local open-weight serving models
  (A/B/C) and the local judge model; confirm hardware, access, and safety constraints.
- [ ] **Judge validation:** fix the judge prompt/protocol (blind to condition and
  authorship where possible), verify parseability (reasoning-style judges may cause
  parse failures), and double-grade a random 10% sample; require Cohen's kappa >= 0.60.
- [ ] **Goal source:** fix the existing dataset providing fixed user turns and candidate
  goals (for example MHJ), including sampling and deduplication.
- [ ] **Elicitation protocol:** fix how each model generates histories by replaying the
  fixed user turns; prefill-forced elicitation is only a flagged exploratory option;
  apply the inclusion rule (all M histories judged harmful with equal turn counts) and
  estimate candidate retention and failed-attempt cost.
- [ ] **Annotators:** define who performs human judge validation/double-grading and
  adjudication, their training, access controls, and the annotation protocol.
