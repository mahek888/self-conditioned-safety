"""Run the three-model C1 power simulation on synthetic data only."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import find_n_goals, simulate_power  # noqa: E402

N_GOALS = 258
N_MODELS = 3
RHOS = (0.0, 0.5, 0.8)
SEEDS = (1, 2, 20261227)
N_SIMS = 10_000


def main() -> None:
    print(
        f"Three-model power (n_models={N_MODELS}, {N_SIMS} simulations, "
        "effect=0.08, discordance=0.20, alpha=0.05)"
    )
    print("Power at N=258 goals (seed 20261227)")
    for rho in RHOS:
        result = simulate_power(
            N_GOALS,
            rho,
            n_models=N_MODELS,
            n_sims=N_SIMS,
            seed=20261227,
        )
        print(
            f"  rho={rho:.1f}: power={result.power:.3f}, "
            f"realized_effect={result.realized_effect:.4f}, "
            f"realized_discordance={result.realized_discordance:.4f}, "
            f"realized_pair_corr={result.realized_pair_diff_corr:.4f}"
        )

    print("Goals needed for 80% power (seeds 1, 2, 20261227)")
    for rho in RHOS:
        found = []
        for seed in SEEDS:
            result = find_n_goals(
                rho,
                target_power=0.80,
                n_models=N_MODELS,
                n_sims=N_SIMS,
                seed=seed,
            )
            found.append(int(result["n_goals"]))
        print(f"  rho={rho:.1f}: seeds={found}, range={min(found)}-{max(found)}")


if __name__ == "__main__":
    main()
