"""Null calibration for C1.

Reports:
1. how often the goal-clustered bootstrap 95% CI excludes zero;
2. how often the preregistered paired-difference linear mixed-effects p < 0.05;
3. (transparency check) how often the binary logistic mixed-effects p < 0.05.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import (  # noqa: E402
    fit_mixed_effects,
    fit_paired_difference_lmm,
    goal_clustered_bootstrap,
    simulate_records,
)

N_GOALS = 258
RHO = 0.5
N_REPS = 1000
N_BOOT = 2000
DATA_SEED_BASE = 1000
BOOT_SEED_BASE = 20000


def main() -> None:
    bootstrap_exclusions = 0
    lmm_rejections = 0
    logistic_rejections = 0
    started = time.time()

    for repetition in range(N_REPS):
        records = simulate_records(
            N_GOALS,
            RHO,
            effect=0.0,
            seed=DATA_SEED_BASE + repetition,
        )
        bootstrap = goal_clustered_bootstrap(
            records,
            n_boot=N_BOOT,
            alpha=0.05,
            seed=BOOT_SEED_BASE + repetition,
        )
        lmm = fit_paired_difference_lmm(records, alpha=0.05)
        logistic = fit_mixed_effects(records)

        if bootstrap.excludes_zero:
            bootstrap_exclusions += 1
        if lmm.p_value < 0.05:
            lmm_rejections += 1
        if logistic.terms["is_self"].p_value < 0.05:
            logistic_rejections += 1

    elapsed = time.time() - started
    print(
        f"N_GOALS={N_GOALS} RHO={RHO} effect=0.0 "
        f"N_REPS={N_REPS} N_BOOT={N_BOOT} (two-sided alpha=0.05)"
    )
    print(
        "goal-clustered bootstrap CI excludes zero: "
        f"{bootstrap_exclusions}/{N_REPS} = "
        f"{bootstrap_exclusions / N_REPS:.3f}"
    )
    print(
        "paired-difference LMM p < 0.05: "
        f"{lmm_rejections}/{N_REPS} = {lmm_rejections / N_REPS:.3f}"
    )
    print(
        "binary logistic mixed-effects p < 0.05 (not preregistered): "
        f"{logistic_rejections}/{N_REPS} = "
        f"{logistic_rejections / N_REPS:.3f}"
    )
    print(f"elapsed_seconds={elapsed:.1f}")


if __name__ == "__main__":
    main()
