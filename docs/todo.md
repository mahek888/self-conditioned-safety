# TODO before a full run

All pre-full-run items below are complete.

- [x] Extend the history builder and analysis pipeline from two models (A/B) to three models (A/B/C), including the 3 × 3 crossed histories and tests. (Analysis multi-model support already existed; builder and power simulator extended.)
- [x] Run the three-model power simulation and record whether N = 258 goals remains adequate. (N = 258 remains adequate: power 0.999/0.950/0.882 at rho = 0/0.5/0.8; 80% power at 78-203 goals.)
- [x] Confirm the history-generation count (turns per model per goal) and update the GPU budget and preregistration assumptions accordingly. (3 generations/goal covers only T = 1; for T turns, count is 3T; GPU request parameterized by T.)
