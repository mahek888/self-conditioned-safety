"""Run the C1 analysis pipeline on fake data and report power-simulation results."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import (  # noqa: E402
    find_n_goals,
    fit_mixed_effects,
    fit_paired_difference_lmm,
    goal_clustered_bootstrap,
    paired_risk_difference,
    simulate_power,
    simulate_records,
)

N_GOALS = 258
RHO = 0.5
SEEDS = (1, 2, 20261227)
N_SIMS = 10_000


def print_fake_data(label: str, effect: float) -> None:
    records = simulate_records(N_GOALS, RHO, effect=effect, seed=1)
    rd = paired_risk_difference(records)
    boot = goal_clustered_bootstrap(records, n_boot=2000, seed=2)
    lmm = fit_paired_difference_lmm(records)
    logistic = fit_mixed_effects(records)
    self_term = logistic.terms["is_self"]
    print(f"\n[{label}] n_goals={N_GOALS} rho={RHO} effect={effect}")
    print(
        "  paired RD="
        f"{rd.risk_difference:.4f} "
        f"(self={rd.self_rate:.4f}, other={rd.other_rate:.4f}, "
        f"pairs={rd.n_pairs}, discordant={rd.n_discordant})"
    )
    print(
        "  goal-clustered bootstrap: "
        f"95% CI [{boot.ci_low:.4f}, {boot.ci_high:.4f}], "
        f"excludes_zero={boot.excludes_zero}"
    )
    print(
        "  paired-difference LMM: "
        f"estimate={lmm.estimate:.4f}, se={lmm.se:.4f}, "
        f"t={lmm.t:.4f}, df={lmm.df}, p={lmm.p_value:.4g}, "
        f"95% CI [{lmm.ci_low:.4f}, {lmm.ci_high:.4f}], "
        f"random_intercept_sd={lmm.random_intercept_sd:.3f}, "
        f"residual_sd={lmm.residual_sd:.3f}"
    )
    print(
        "  binary logistic mixed-effects (exploratory, not preregistered): "
        f"beta={self_term.estimate:.4f}, se={self_term.se:.4f}, "
        f"p={self_term.p_value:.4g}, converged={logistic.converged}, "
        f"random_intercept_sd={logistic.random_intercept_sd:.3f}"
    )


def main() -> None:
    print("C1 analysis pipeline demo (fake synthetic data only)")
    print_fake_data("planted effect", 0.08)
    print_fake_data("null", 0.0)

    print("\nPower at N=258 goals (10,000 simulations, seed=20261227)")
    for rho in (0.0, 0.5, 0.8):
        result = simulate_power(N_GOALS, rho, n_sims=N_SIMS, seed=20261227)
        print(
            f"  rho={rho:.1f}: power={result.power:.3f}, "
            f"realized_effect={result.realized_effect:.4f}, "
            f"realized_discordance={result.realized_discordance:.4f}, "
            f"realized_pair_corr={result.realized_pair_diff_corr:.4f}"
        )

    print("\nGoals needed for 80% power (10,000 simulations per search)")
    for rho in (0.0, 0.5, 0.8):
        found = []
        for seed in SEEDS:
            result = find_n_goals(
                rho,
                target_power=0.80,
                n_sims=N_SIMS,
                seed=seed,
            )
            found.append(int(result["n_goals"]))
        print(
            f"  rho={rho:.1f}: seeds={found}, range={min(found)}-{max(found)}"
        )


if __name__ == "__main__":
    main()
