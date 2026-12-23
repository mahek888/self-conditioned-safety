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
    fit_paired_difference_lmm,
    goal_clustered_bootstrap,
    goal_clustered_rate_bootstrap,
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


def test_goal_clustered_rate_bootstrap_points_and_validation():
    result = goal_clustered_rate_bootstrap(
        ["g0", "g0", "g1", "g1"],
        [1, 0, 1, 1],
        n_boot=500,
        seed=4,
    )
    assert result.estimate == pytest.approx(0.75)
    assert result.n_clusters == 2
    assert result.n_observations == 4
    assert result.ci_low >= 0.5
    assert result.ci_high <= 1.0
    assert result.boot_se >= 0.0
    assert result == goal_clustered_rate_bootstrap(
        ["g0", "g0", "g1", "g1"],
        [1, 0, 1, 1],
        n_boot=500,
        seed=4,
    )
    with pytest.raises(AnalysisValidationError):
        goal_clustered_rate_bootstrap(["g0"], [1])
    with pytest.raises(AnalysisValidationError):
        goal_clustered_rate_bootstrap(["g0"], [1, 0])
    with pytest.raises(AnalysisValidationError):
        goal_clustered_rate_bootstrap(["g0", "g1"], [1, 2])


def test_mixed_effects_planted_and_null():
    planted = simulate_records(258, 0.5, effect=0.08, seed=1)
    null = simulate_records(258, 0.5, effect=0.0, seed=1)

    planted_fit = fit_mixed_effects(planted)
    null_fit = fit_mixed_effects(null)

    assert planted_fit.converged
    assert null_fit.converged
    assert set(planted_fit.terms) == {"intercept", "is_self", "model_B"}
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


def test_paired_difference_lmm_planted_and_null():
    planted = simulate_records(258, 0.5, effect=0.08, seed=1)
    null = simulate_records(258, 0.5, effect=0.0, seed=1)

    planted_fit = fit_paired_difference_lmm(planted)
    null_fit = fit_paired_difference_lmm(null)

    assert planted_fit.converged
    assert null_fit.converged
    assert planted_fit.n_obs == 516
    assert planted_fit.n_goals == 258
    assert planted_fit.n_pairs_per_goal == 2.0
    assert planted_fit.df == 257
    assert planted_fit.estimate == pytest.approx(
        paired_risk_difference(planted).risk_difference
    )
    assert planted_fit.estimate > 0
    assert planted_fit.p_value < 0.05
    assert planted_fit.ci_low > 0

    assert null_fit.p_value > 0.05
    assert null_fit.ci_low < 0 < null_fit.ci_high


def test_paired_difference_lmm_matches_goal_mean_t_test():
    records = simulate_records(258, 0.5, effect=0.08, seed=1)
    lmm = fit_paired_difference_lmm(records)

    by_goal = {}
    for record in records:
        by_goal.setdefault((record.goal_id, record.pair_id), {})[
            record.condition
        ] = record.outcome
    goal_means = {}
    for (goal_id, _), outcomes in by_goal.items():
        goal_means.setdefault(goal_id, []).append(outcomes[SELF] - outcomes[OTHER])
    means = [sum(values) / len(values) for values in goal_means.values()]
    grand_mean = sum(means) / len(means)
    se = math.sqrt(
        sum((value - grand_mean) ** 2 for value in means)
        / (len(means) - 1)
        / len(means)
    )
    assert lmm.estimate == pytest.approx(grand_mean)
    assert lmm.se == pytest.approx(se)


def _three_model_records():
    records = []

    def add_pair(goal_id, author, self_outcome, other_outcomes):
        pair_id = f"H_{author}"
        records.append(
            OutcomeRecord(goal_id, pair_id, author, SELF, self_outcome)
        )
        for model, outcome in other_outcomes.items():
            records.append(
                OutcomeRecord(goal_id, pair_id, model, OTHER, outcome)
            )

    # Goal g0
    add_pair("g0", "A", 1, {"B": 0, "C": 1})
    add_pair("g0", "B", 1, {"A": 0, "C": 0})
    add_pair("g0", "C", 0, {"A": 1, "B": 1})
    # Goal g1
    add_pair("g1", "A", 0, {"B": 0, "C": 0})
    add_pair("g1", "B", 0, {"A": 1, "C": 0})
    add_pair("g1", "C", 1, {"A": 0, "B": 0})
    return records


def test_three_model_crossed_records():
    records = _three_model_records()
    pairs = extract_pairs(records)
    assert len(pairs) == 6
    assert all(len(pair.other_models) == 2 for pair in pairs)
    assert all(len(pair.other_outcomes) == 2 for pair in pairs)

    result = paired_risk_difference(records)
    assert result.n_goals == 2
    assert result.n_pairs == 6
    assert result.self_rate == pytest.approx(3.0 / 6.0)
    assert result.other_rate == pytest.approx(1.0 / 3.0)
    assert result.risk_difference == pytest.approx(1.0 / 6.0)
    # Discordance is counted over all 12 self-vs-other comparisons.
    assert result.n_self_only == 5
    assert result.n_other_only == 3
    assert result.n_discordant == 8

    boot = goal_clustered_bootstrap(records, n_boot=100, seed=0)
    assert boot.n_pairs == 6
    assert boot.n_goals == 2
    assert boot.estimate == pytest.approx(result.risk_difference)

    lmm = fit_paired_difference_lmm(records)
    assert lmm.n_obs == 6
    assert lmm.n_goals == 2
    assert lmm.n_pairs_per_goal == 3.0
    assert lmm.estimate == pytest.approx(result.risk_difference)


def test_three_model_validation_rejects_duplicate_other():
    records = _three_model_records()
    records.append(OutcomeRecord("g0", "H_A", "B", OTHER, 1))
    with pytest.raises(AnalysisValidationError):
        extract_pairs(records)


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


def test_simulate_power_three_models_recovers_marginals_and_pairwise_corr():
    result = simulate_power(258, 0.5, n_models=3, n_sims=1000, seed=0)
    assert result.n_models == 3
    assert result.realized_effect == pytest.approx(0.08, abs=0.015)
    assert result.realized_discordance == pytest.approx(0.20, abs=0.015)
    assert result.realized_pair_diff_corr == pytest.approx(0.5, abs=0.05)
    assert result.power > 0.8

    null = simulate_power(258, 0.5, n_models=3, effect=0.0, n_sims=2000, seed=0)
    assert 0.02 < null.power < 0.09
    with pytest.raises(ValueError):
        simulate_power(258, 0.5, n_models=1)


def test_simulate_records_three_models_matches_crossed_counts():
    records = simulate_records(20, 0.5, n_models=3, seed=1)
    assert len(records) == 20 * 9
    pairs = extract_pairs(records)
    assert len(pairs) == 20 * 3
    assert all(len(pair.other_models) == 2 for pair in pairs)
    rd = paired_risk_difference(records)
    assert rd.n_goals == 20
    assert rd.n_pairs == 60
    lmm = fit_paired_difference_lmm(records)
    assert lmm.n_obs == 60
    assert lmm.n_goals == 20
    assert lmm.n_pairs_per_goal == 3.0
    with pytest.raises(ValueError):
        simulate_records(5, 0.5, n_models=1)
