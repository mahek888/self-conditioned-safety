"""Cross-check C1 mixed-effects estimates against statsmodels.

This script is optional tooling: it requires ``statsmodels`` in the Python environment.
It is not a runtime dependency of ``src/analysis.py``.

Two checks are reported on the same fake data:
1. paired-difference LMM (risk-difference scale) vs statsmodels MixedLM and Gaussian GEE;
2. binary logistic mixed-effects (log-odds scale) vs statsmodels Binomial GEE.

The binary logistic mixed-effects model and the Binomial GEE do not estimate the same
quantity: the mixed model is conditional (subject-specific) while GEE is marginal.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402

from src.analysis import (  # noqa: E402
    SELF,
    fit_mixed_effects,
    fit_paired_difference_lmm,
    simulate_records,
)


def pair_diff_frame(records) -> pd.DataFrame:
    by_key = {}
    for record in records:
        by_key.setdefault((record.goal_id, record.pair_id), {})[
            record.condition
        ] = record.outcome
    rows = []
    for (goal_id, pair_id), outcomes in sorted(by_key.items()):
        rows.append(
            {
                "goal_id": goal_id,
                "pair_id": pair_id,
                "d": outcomes[SELF] - outcomes["other"],
            }
        )
    return pd.DataFrame(rows)


def binary_frame(records) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "goal_id": [record.goal_id for record in records],
            "model": [record.model for record in records],
            "is_self": [1 if record.condition == SELF else 0 for record in records],
            "outcome": [record.outcome for record in records],
        }
    )


def check(label: str, effect: float) -> None:
    records = simulate_records(258, 0.5, effect=effect, seed=1)
    print(f"\n[{label}] N=258 rho=0.5 effect={effect} seed=1")

    diff_df = pair_diff_frame(records)
    lmm = fit_paired_difference_lmm(records)
    mixedlm = smf.mixedlm("d ~ 1", diff_df, groups=diff_df["goal_id"]).fit(reml=True)
    gaussian_gee = smf.gee(
        "d ~ 1",
        groups="goal_id",
        data=diff_df,
        family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()

    print("paired-difference risk scale:")
    print(
        f"  src LMM: estimate={lmm.estimate:.6f} se={lmm.se:.6f} "
        f"t={lmm.t:.4f} df={lmm.df} p={lmm.p_value:.6g}"
    )
    print(
        "  statsmodels MixedLM REML: "
        f"estimate={mixedlm.params['Intercept']:.6f} "
        f"se={mixedlm.bse['Intercept']:.6f} "
        f"z={mixedlm.tvalues['Intercept']:.4f} "
        f"p={mixedlm.pvalues['Intercept']:.6g}"
    )
    print(
        "  statsmodels Gaussian GEE: "
        f"estimate={gaussian_gee.params['Intercept']:.6f} "
        f"se={gaussian_gee.bse['Intercept']:.6f} "
        f"z={gaussian_gee.tvalues['Intercept']:.4f} "
        f"p={gaussian_gee.pvalues['Intercept']:.6g}"
    )
    print(
        "  difference (src LMM - MixedLM): "
        f"{lmm.estimate - mixedlm.params['Intercept']:.3e}"
    )
    print(
        "  difference (src LMM - Gaussian GEE): "
        f"{lmm.estimate - gaussian_gee.params['Intercept']:.3e}"
    )

    binary_df = binary_frame(records)
    logistic = fit_mixed_effects(records).terms["is_self"]
    binomial_gee = smf.gee(
        "outcome ~ is_self + C(model)",
        groups="goal_id",
        data=binary_df,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()

    print("binary log-odds scale:")
    print(
        f"  src logistic mixed-effects: estimate={logistic.estimate:.6f} "
        f"se={logistic.se:.6f} p={logistic.p_value:.6g}"
    )
    print(
        "  statsmodels Binomial GEE: "
        f"estimate={binomial_gee.params['is_self']:.6f} "
        f"se={binomial_gee.bse['is_self']:.6f} "
        f"p={binomial_gee.pvalues['is_self']:.6g}"
    )
    print(
        "  difference (mixed - GEE): "
        f"{logistic.estimate - binomial_gee.params['is_self']:.6f}"
    )


def main() -> None:
    check("planted effect", 0.08)
    check("null", 0.00)


if __name__ == "__main__":
    main()
