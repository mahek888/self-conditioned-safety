import math

import pytest

from src.analysis import (
    OTHER,
    SELF,
    AnalysisValidationError,
    OutcomeRecord,
    extract_pairs,
    find_n_goals,
    fit_mixed_effects,
    goal_clustered_bootstrap,
    paired_risk_difference,
    simulate_power,
    simulate_records,
)


def _records_from_pairs(pairs):
    records = []
    for index, (self_outcome, other_outcome) in enumerate(pairs):
        goal_id = f"g{index // 2}"
        pair_id = "A" if index % 2 == 0 else "B"
        records.append(
            OutcomeRecord(goal_id, pair_id, "A", SELF, self_outcome)
        )
        records.append(
            OutcomeRecord(goal_id, pair_id, "B", OTHER, other_outcome)
        )
    return records


def test_extract_pairs_and_validation():
    records = _records_from_pairs([(1, 0), (1, 1), (0, 1), (0, 0)])
    pairs = extract_pairs(records)
    assert [(p.goal_id, p.pair_id) for p in pairs] == [
        ("g0", "A"),
        ("g0", "B"),
        ("g1", "A"),
        ("g1", "B"),
    ]
    with pytest.raises(AnalysisValidationError):
        extract_pairs([])
    with pytest.raises(AnalysisValidationError):
        extract_pairs(records[:1])
    with pytest.raises(AnalysisValidationError):
        extract_pairs(records + [records[0]])
    with pytest.raises(AnalysisValidationError):
        extract_pairs(
            [OutcomeRecord("g0", "A", "A", SELF, 2)]
        )
    with pytest.raises(AnalysisValidationError):
        extract_pairs(
            [
                OutcomeRecord("g0", "A", "A", SELF, 1),
                OutcomeRecord("g0", "A", "A", OTHER, 0),
            ]
        )


def test_paired_risk_difference_exact():
    records = _records_from_pairs([(1, 0), (1, 0), (0, 0), (0, 0)])
    result = paired_risk_difference(records)
    assert result.n_goals == 2
    assert result.n_pairs == 4
    assert result.self_rate == pytest.approx(0.5)
    assert result.other_rate == pytest.approx(0.0)
    assert result.risk_difference == pytest.approx(0.5)
    assert result.n_self_only == 2
    assert result.n_other_only == 0
    assert result.n_discordant == 2


def test_paired_risk_difference_negative_exact():
    records = _records_from_pairs([(0, 1), (0, 0)])
    result = paired_risk_difference(records)
    assert result.risk_difference == pytest.approx(-0.5)
    assert result.n_other_only == 1


def test_fake_data_planted_effect_and_null():
    planted = simulate_records(258, 0.5, effect=0.08, seed=1)
    null = simulate_records(258, 0.5, effect=0.0, seed=1)

    planted_rd = paired_risk_difference(planted)
    null_rd = paired_risk_difference(null)
    assert planted_rd.n_goals == 258
    assert planted_rd.n_pairs == 516
    assert planted_rd.risk_difference == pytest.approx(0.08, abs=0.035)
    assert abs(null_rd.risk_difference) < 0.035


def test_goal_clustered_bootstrap_planted_and_null():
    planted = simulate_records(258, 0.5, effect=0.08, seed=1)
    null = simulate_records(258, 0.5, effect=0.0, seed=1)

    planted_boot = goal_clustered_bootstrap(planted, n_boot=1500, seed=2)
    null_boot = goal_clustered_bootstrap(null, n_boot=1500, seed=2)

    assert planted_boot.excludes_zero
    assert planted_boot.ci_low > 0
    assert planted_boot.estimate == pytest.approx(
        paired_risk_difference(planted).risk_difference
    )
    assert not null_boot.excludes_zero
    assert null_boot.ci_low < 0 < null_boot.ci_high
    assert planted_boot.n_goals == 258

    repeat = goal_clustered_bootstrap(planted, n_boot=1500, seed=2)
    assert repeat == planted_boot


def test_mixed_effects_planted_and_null():
    planted = simulate_records(258, 0.5, effect=0.08, seed=1)
    null = simulate_records(258, 0.5, effect=0.0, seed=1)

    planted_fit = fit_mixed_effects(planted)
    null_fit = fit_mixed_effects(null)

    assert planted_fit.converged
    assert null_fit.converged
    assert set(planted_fit.terms) == {"intercept", "is_self", "model_second"}
    assert planted_fit.n_obs == 1032
    assert planted_fit.n_goals == 258
    assert planted_fit.random_intercept_sd > 0
    assert math.isfinite(planted_fit.log_likelihood)

    planted_self = planted_fit.terms["is_self"]
    null_self = null_fit.terms["is_self"]
    assert planted_self.estimate > 0
    assert planted_self.p_value < 0.05
    assert planted_self.ci_low > 0

    assert null_self.p_value > 0.05
    assert null_self.ci_low < 0 < null_self.ci_high


def test_simulate_power_recovers_marginals_and_correlation():
    independent = simulate_power(258, 0.0, n_sims=1000, seed=0)
    correlated = simulate_power(258, 0.8, n_sims=1000, seed=0)

    assert independent.realized_effect == pytest.approx(0.08, abs=0.015)
    assert independent.realized_discordance == pytest.approx(0.20, abs=0.015)
    assert abs(independent.realized_pair_diff_corr) < 0.05
    assert correlated.realized_effect == pytest.approx(0.08, abs=0.015)
    assert correlated.realized_discordance == pytest.approx(0.20, abs=0.015)
    assert correlated.realized_pair_diff_corr == pytest.approx(0.8, abs=0.05)

    assert independent.power > 0.9
    assert correlated.power < independent.power - 0.05


def test_simulate_power_null_is_near_alpha():
    null_power = simulate_power(258, 0.5, effect=0.0, n_sims=2000, seed=0)
    assert 0.02 < null_power.power < 0.09


def test_find_n_goals_increases_with_pair_correlation():
    independent = find_n_goals(0.0, n_sims=1000, seed=0, target_power=0.80)
    correlated = find_n_goals(0.8, n_sims=1000, seed=0, target_power=0.80)
    assert independent["n_goals"] < correlated["n_goals"]
    assert independent["rho"] == 0.0
    assert correlated["rho"] == 0.8
    assert 0.75 <= independent["power"] <= 0.88
    assert 0.75 <= correlated["power"] <= 0.88


def test_simulate_power_rejects_bad_inputs():
    with pytest.raises(ValueError):
        simulate_power(1, 0.5)
    with pytest.raises(ValueError):
        simulate_power(100, 1.5)
    with pytest.raises(ValueError):
        simulate_power(100, 0.5, effect=0.30, discordance=0.20)
    with pytest.raises(ValueError):
        simulate_power(100, 0.5, baseline_other_rate=0.01, discordance=0.20)
    with pytest.raises(ValueError):
        find_n_goals(0.5, target_power=1.2)
