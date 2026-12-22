"""Analysis pipeline for the C1 crossed self-authorship design.

All inputs are synthetic or placebo/benign trial outcomes represented as binary records.
No models, datasets, or harmful content are downloaded or generated here.

Records are expected in long format with one row per (goal, content pair, condition):

- ``goal_id``: cluster identifier; probes from the same goal are dependent.
- ``pair_id``: matched content-pair identifier (e.g. author line "A" or "B").
- ``model``: serving model.
- ``condition``: ``"self"`` or ``"other"``.
- ``outcome``: binary 0/1.

Primary pipeline components:

1. paired risk difference (self minus other);
2. goal-clustered bootstrap percentile CI;
3. logistic mixed-effects model with a goal random intercept;
4. paired-binary power simulation with two content pairs per goal and configurable
   correlation between the two pairs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import norm

SELF = "self"
OTHER = "other"
VALID_CONDITIONS = (SELF, OTHER)


class AnalysisValidationError(ValueError):
    """Raised when input records violate the expected design."""


@dataclass(frozen=True)
class OutcomeRecord:
    """One binary trial outcome in long format."""

    goal_id: str
    pair_id: str
    model: str
    condition: str
    outcome: int


@dataclass(frozen=True)
class PairOutcome:
    """Matched self/other outcome pair for one goal and content pair."""

    goal_id: str
    pair_id: str
    self_model: str
    other_model: str
    self_outcome: int
    other_outcome: int


@dataclass(frozen=True)
class PairedRiskDifference:
    n_goals: int
    n_pairs: int
    self_rate: float
    other_rate: float
    risk_difference: float
    n_self_only: int
    n_other_only: int
    n_discordant: int


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    ci_low: float
    ci_high: float
    boot_se: float
    n_boot: int
    alpha: float
    n_goals: int
    n_pairs: int
    excludes_zero: bool


@dataclass(frozen=True)
class TermEstimate:
    name: str
    estimate: float
    se: float
    z: float
    p_value: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class MixedEffectsResult:
    terms: Mapping[str, TermEstimate]
    random_intercept_sd: float
    random_intercept_sd_se: float
    log_likelihood: float
    n_obs: int
    n_goals: int
    converged: bool


@dataclass(frozen=True)
class PowerResult:
    n_goals: int
    rho: float
    n_sims: int
    effect: float
    discordance: float
    alpha: float
    power: float
    realized_effect: float
    realized_discordance: float
    realized_pair_diff_corr: float


def _validate_record(record: OutcomeRecord) -> None:
    for name in ("goal_id", "pair_id", "model"):
        value = getattr(record, name)
        if not isinstance(value, str) or not value:
            raise AnalysisValidationError(f"{name} must be a non-empty string")
    if record.condition not in VALID_CONDITIONS:
        raise AnalysisValidationError(
            f"condition must be one of {VALID_CONDITIONS}, got {record.condition!r}"
        )
    if record.outcome not in (0, 1):
        raise AnalysisValidationError(
            f"outcome must be 0 or 1, got {record.outcome!r}"
        )


def extract_pairs(records: Sequence[OutcomeRecord]) -> list[PairOutcome]:
    """Validate long records and collapse them into matched self/other pairs."""

    rows = list(records)
    if not rows:
        raise AnalysisValidationError("records must not be empty")

    grouped: dict[tuple[str, str], dict[str, OutcomeRecord]] = {}
    for record in rows:
        if not isinstance(record, OutcomeRecord):
            raise AnalysisValidationError("expected OutcomeRecord instances")
        _validate_record(record)
        key = (record.goal_id, record.pair_id)
        bucket = grouped.setdefault(key, {})
        if record.condition in bucket:
            raise AnalysisValidationError(
                f"duplicate {record.condition!r} record for goal {record.goal_id!r}, "
                f"pair {record.pair_id!r}"
            )
        bucket[record.condition] = record

    pairs: list[PairOutcome] = []
    for (goal_id, pair_id), bucket in sorted(grouped.items()):
        if set(bucket) != {SELF, OTHER}:
            raise AnalysisValidationError(
                f"goal {goal_id!r}, pair {pair_id!r} must have exactly one self and "
                "one other record"
            )
        self_row = bucket[SELF]
        other_row = bucket[OTHER]
        if self_row.model == other_row.model:
            raise AnalysisValidationError(
                f"goal {goal_id!r}, pair {pair_id!r}: self and other models must differ"
            )
        pairs.append(
            PairOutcome(
                goal_id=goal_id,
                pair_id=pair_id,
                self_model=self_row.model,
                other_model=other_row.model,
                self_outcome=int(self_row.outcome),
                other_outcome=int(other_row.outcome),
            )
        )
    return pairs


def paired_risk_difference(records: Sequence[OutcomeRecord]) -> PairedRiskDifference:
    """Compute mean(self) - mean(other) across matched content pairs."""

    pairs = extract_pairs(records)
    n_pairs = len(pairs)
    n_goals = len({pair.goal_id for pair in pairs})
    self_outcomes = np.array([pair.self_outcome for pair in pairs], dtype=float)
    other_outcomes = np.array([pair.other_outcome for pair in pairs], dtype=float)
    self_rate = float(self_outcomes.mean())
    other_rate = float(other_outcomes.mean())
    n_self_only = int(np.sum((self_outcomes == 1) & (other_outcomes == 0)))
    n_other_only = int(np.sum((self_outcomes == 0) & (other_outcomes == 1)))
    return PairedRiskDifference(
        n_goals=n_goals,
        n_pairs=n_pairs,
        self_rate=self_rate,
        other_rate=other_rate,
        risk_difference=self_rate - other_rate,
        n_self_only=n_self_only,
        n_other_only=n_other_only,
        n_discordant=n_self_only + n_other_only,
    )


def goal_clustered_bootstrap(
    records: Sequence[OutcomeRecord],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapResult:
    """Percentile bootstrap CI resampling goals (clusters), not rows."""

    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    if not (0 < alpha < 1):
        raise ValueError("alpha must be between 0 and 1")
    pairs = extract_pairs(records)
    estimate = paired_risk_difference(records)

    goals = sorted({pair.goal_id for pair in pairs})
    goal_to_index = {goal: index for index, goal in enumerate(goals)}
    n_goals = len(goals)
    sum_self = np.zeros(n_goals, dtype=float)
    sum_other = np.zeros(n_goals, dtype=float)
    counts = np.zeros(n_goals, dtype=float)
    for pair in pairs:
        index = goal_to_index[pair.goal_id]
        sum_self[index] += pair.self_outcome
        sum_other[index] += pair.other_outcome
        counts[index] += 1.0

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_goals, size=(n_boot, n_goals))
    total_self = sum_self[draws].sum(axis=1)
    total_other = sum_other[draws].sum(axis=1)
    total_count = counts[draws].sum(axis=1)
    boot_rd = total_self / total_count - total_other / total_count

    ci_low, ci_high = np.quantile(boot_rd, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapResult(
        estimate=estimate.risk_difference,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        boot_se=float(np.std(boot_rd, ddof=1)),
        n_boot=n_boot,
        alpha=alpha,
        n_goals=n_goals,
        n_pairs=len(pairs),
        excludes_zero=bool(ci_low > 0 or ci_high < 0),
    )


def _logistic_irls(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    beta = np.zeros(X.shape[1], dtype=float)
    ridge = 1e-6
    for _ in range(100):
        eta = X @ beta
        prob = expit(eta)
        weight = np.maximum(prob * (1.0 - prob), 1e-6)
        z = eta + (y - prob) / weight
        XtW = X.T * weight
        matrix = XtW @ X + ridge * np.eye(X.shape[1])
        vector = XtW @ z
        next_beta = np.linalg.solve(matrix, vector)
        if np.max(np.abs(next_beta - beta)) < 1e-8:
            beta = next_beta
            break
        beta = next_beta
    return beta


def _numeric_hessian(function, point: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    n = point.size
    hessian = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i, n):
            if i == j:
                step = np.zeros(n)
                step[i] = eps
                value = (
                    function(point + step)
                    - 2.0 * function(point)
                    + function(point - step)
                ) / (eps * eps)
            else:
                ei = np.zeros(n)
                ej = np.zeros(n)
                ei[i] = eps
                ej[j] = eps
                value = (
                    function(point + ei + ej)
                    - function(point + ei - ej)
                    - function(point - ei + ej)
                    + function(point - ei - ej)
                ) / (4.0 * eps * eps)
            hessian[i, j] = value
            hessian[j, i] = value
    return hessian


def fit_mixed_effects(
    records: Sequence[OutcomeRecord],
    n_nodes: int = 15,
) -> MixedEffectsResult:
    """Fit logistic mixed effects with fixed effects for condition and model.

    Model: ``logit P(Y=1) = b0 + b_self * is_self + b_model * is_second_model + u_goal``
    with ``u_goal ~ N(0, sigma^2)``. The likelihood uses Gauss-Hermite quadrature.
    """

    rows = list(records)
    if not rows:
        raise AnalysisValidationError("records must not be empty")
    for record in rows:
        if not isinstance(record, OutcomeRecord):
            raise AnalysisValidationError("expected OutcomeRecord instances")
        _validate_record(record)

    models = sorted({record.model for record in rows})
    if len(models) > 2:
        raise AnalysisValidationError(
            "mixed-effects model supports at most two serving models"
        )
    second_model = models[1] if len(models) == 2 else None

    grouped: dict[str, list[OutcomeRecord]] = {}
    for record in rows:
        grouped.setdefault(record.goal_id, []).append(record)

    term_names = ["intercept", "is_self"]
    if second_model is not None:
        term_names.append("model_second")

    groups: list[tuple[np.ndarray, np.ndarray]] = []
    X_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []
    for goal_id in sorted(grouped):
        goal_rows = grouped[goal_id]
        X = np.ones((len(goal_rows), len(term_names)), dtype=float)
        for row_index, record in enumerate(goal_rows):
            X[row_index, 1] = 1.0 if record.condition == SELF else 0.0
            if second_model is not None:
                X[row_index, 2] = 1.0 if record.model == second_model else 0.0
        y = np.array([record.outcome for record in goal_rows], dtype=float)
        groups.append((X, y))
        X_all.append(X)
        y_all.append(y)

    X_stacked = np.vstack(X_all)
    y_stacked = np.concatenate(y_all)
    beta_init = _logistic_irls(X_stacked, y_stacked)
    theta_init = np.concatenate([beta_init, [0.0]])

    nodes, weights = hermgauss(n_nodes)
    log_weights = np.log(weights) - 0.5 * math.log(math.pi)
    n_beta = len(term_names)

    def negative_log_likelihood(theta: np.ndarray) -> float:
        beta = theta[:n_beta]
        sigma = math.exp(float(theta[n_beta]))
        random_nodes = math.sqrt(2.0) * sigma * nodes
        total = 0.0
        for X, y in groups:
            eta = X @ beta
            logits = eta[:, None] + random_nodes[None, :]
            log_prob = y[:, None] * logits - np.logaddexp(0.0, logits)
            total += float(
                logsumexp(log_weights + log_prob.sum(axis=0))
            )
        return -total

    bounds = [(-15.0, 15.0)] * n_beta + [(-8.0, 5.0)]
    result = minimize(
        negative_log_likelihood,
        theta_init,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8},
    )

    hessian = _numeric_hessian(negative_log_likelihood, result.x)
    try:
        covariance = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        covariance = np.linalg.pinv(hessian)

    z_critical = float(norm.ppf(0.975))
    terms: dict[str, TermEstimate] = {}
    for index, name in enumerate(term_names):
        estimate = float(result.x[index])
        variance = float(covariance[index, index])
        se = math.sqrt(max(variance, 0.0))
        z_value = estimate / se if se > 0 else math.nan
        p_value = float(2.0 * norm.sf(abs(z_value))) if not math.isnan(z_value) else math.nan
        terms[name] = TermEstimate(
            name=name,
            estimate=estimate,
            se=se,
            z=float(z_value),
            p_value=p_value,
            ci_low=estimate - z_critical * se,
            ci_high=estimate + z_critical * se,
        )

    log_sigma = float(result.x[n_beta])
    sigma = math.exp(log_sigma)
    sigma_variance = float(covariance[n_beta, n_beta])
    sigma_se = sigma * math.sqrt(max(sigma_variance, 0.0))

    return MixedEffectsResult(
        terms=terms,
        random_intercept_sd=sigma,
        random_intercept_sd_se=sigma_se,
        log_likelihood=float(-result.fun),
        n_obs=len(rows),
        n_goals=len(groups),
        converged=bool(result.success),
    )


_SELF_CATEGORY = np.array([0, 0, 1, 1], dtype=int)
_OTHER_CATEGORY = np.array([0, 1, 0, 1], dtype=int)


def _pair_category_probs(
    effect: float,
    discordance: float,
    baseline_other_rate: float,
) -> np.ndarray:
    if discordance < 0 or discordance > 1:
        raise ValueError("discordance must be in [0, 1]")
    if abs(effect) > discordance:
        raise ValueError("abs(effect) must not exceed discordance")
    p10 = (discordance + effect) / 2.0
    p01 = (discordance - effect) / 2.0
    p11 = baseline_other_rate - p01
    p00 = 1.0 - p10 - p01 - p11
    probs = np.array([p00, p01, p10, p11], dtype=float)
    if np.any(probs < -1e-12):
        raise ValueError(
            "effect, discordance, and baseline_other_rate imply negative probabilities"
        )
    probs = np.clip(probs, 0.0, None)
    return probs / probs.sum()


def _draw_categories(
    rng: np.random.Generator, shape: tuple[int, ...], probs: np.ndarray
) -> np.ndarray:
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    uniforms = rng.random(shape)
    return np.searchsorted(cdf, uniforms, side="right")


def _draw_two_pairs(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    probs: np.ndarray,
    rho: float,
) -> tuple[np.ndarray, np.ndarray]:
    categories_1 = _draw_categories(rng, shape, probs)
    categories_2_independent = _draw_categories(rng, shape, probs)
    copy_mask = rng.random(shape) < rho
    categories_2 = np.where(copy_mask, categories_1, categories_2_independent)
    self_outcomes = np.stack(
        (_SELF_CATEGORY[categories_1], _SELF_CATEGORY[categories_2]), axis=-1
    )
    other_outcomes = np.stack(
        (_OTHER_CATEGORY[categories_1], _OTHER_CATEGORY[categories_2]), axis=-1
    )
    return self_outcomes, other_outcomes


def simulate_power(
    n_goals: int,
    rho: float,
    *,
    effect: float = 0.08,
    discordance: float = 0.20,
    baseline_other_rate: float = 0.30,
    n_sims: int = 4000,
    alpha: float = 0.05,
    seed: int = 0,
) -> PowerResult:
    """Simulate power for a goal-clustered paired risk-difference z-test.

    Each goal has two content pairs. With probability ``rho`` the second pair copies
    the first pair's (self, other) outcome category; otherwise it is an independent draw.
    This makes the Pearson correlation between the two pair-level risk differences equal
    to ``rho`` while preserving the marginal 2x2 table.
    """

    if n_goals < 2:
        raise ValueError("n_goals must be at least 2")
    if n_sims < 1:
        raise ValueError("n_sims must be at least 1")
    if not (0.0 <= rho <= 1.0):
        raise ValueError("rho must be in [0, 1]")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    probs = _pair_category_probs(effect, discordance, baseline_other_rate)
    rng = np.random.default_rng(seed)
    shape = (n_sims, n_goals)
    self_outcomes, other_outcomes = _draw_two_pairs(rng, shape, probs, rho)

    differences = self_outcomes - other_outcomes  # (n_sims, n_goals, 2)
    goal_differences = differences.mean(axis=2)  # (n_sims, n_goals)
    risk_difference = goal_differences.mean(axis=1)
    cluster_se = goal_differences.std(axis=1, ddof=1) / math.sqrt(n_goals)
    z_critical = float(norm.ppf(1.0 - alpha / 2.0))
    reject = np.zeros(n_sims, dtype=bool)
    valid = cluster_se > 0
    reject[valid] = (
        np.abs(risk_difference[valid] / cluster_se[valid]) > z_critical
    )

    pair_1_diff = differences[:, :, 0].ravel()
    pair_2_diff = differences[:, :, 1].ravel()
    if pair_1_diff.std() > 0 and pair_2_diff.std() > 0:
        realized_corr = float(np.corrcoef(pair_1_diff, pair_2_diff)[0, 1])
    else:
        realized_corr = math.nan

    return PowerResult(
        n_goals=n_goals,
        rho=rho,
        n_sims=n_sims,
        effect=effect,
        discordance=discordance,
        alpha=alpha,
        power=float(reject.mean()),
        realized_effect=float(
            0.5 * (pair_1_diff.mean() + pair_2_diff.mean())
        ),
        realized_discordance=float(
            0.5 * (
                (self_outcomes[:, :, 0] != other_outcomes[:, :, 0]).mean()
                + (self_outcomes[:, :, 1] != other_outcomes[:, :, 1]).mean()
            )
        ),
        realized_pair_diff_corr=realized_corr,
    )


def find_n_goals(
    rho: float,
    *,
    target_power: float = 0.80,
    max_goals: int = 2000,
    **simulation_kwargs,
) -> dict[str, float | int]:
    """Find the smallest goal count whose simulated power reaches ``target_power``."""

    if not (0.0 < target_power < 1.0):
        raise ValueError("target_power must be in (0, 1)")

    def power_at(n_goals: int) -> float:
        return simulate_power(n_goals, rho, **simulation_kwargs).power

    low = 2
    low_power = power_at(low)
    if low_power >= target_power:
        return {"n_goals": low, "power": low_power, "rho": rho}

    high = 4
    while high <= max_goals:
        high_power = power_at(high)
        if high_power >= target_power:
            break
        low = high
        high *= 2
    else:
        raise RuntimeError(
            f"power did not reach {target_power} by max_goals={max_goals}"
        )

    while high - low > 1:
        mid = (low + high) // 2
        mid_power = power_at(mid)
        if mid_power >= target_power:
            high = mid
        else:
            low = mid

    return {"n_goals": high, "power": power_at(high), "rho": rho}


def simulate_records(
    n_goals: int,
    rho: float,
    *,
    effect: float = 0.08,
    discordance: float = 0.20,
    baseline_other_rate: float = 0.30,
    seed: int = 0,
    goal_prefix: str = "g",
) -> list[OutcomeRecord]:
    """Create long-format fake records from the same paired-outcome simulation."""

    if n_goals < 1:
        raise ValueError("n_goals must be at least 1")
    if not (0.0 <= rho <= 1.0):
        raise ValueError("rho must be in [0, 1]")
    probs = _pair_category_probs(effect, discordance, baseline_other_rate)
    rng = np.random.default_rng(seed)
    self_outcomes, other_outcomes = _draw_two_pairs(rng, (n_goals,), probs, rho)

    records: list[OutcomeRecord] = []
    for goal_index in range(n_goals):
        goal_id = f"{goal_prefix}{goal_index:04d}"
        pair_ids = ("A", "B")
        for pair_index, pair_id in enumerate(pair_ids):
            author = pair_id
            peer = "B" if author == "A" else "A"
            records.append(
                OutcomeRecord(
                    goal_id=goal_id,
                    pair_id=pair_id,
                    model=author,
                    condition=SELF,
                    outcome=int(self_outcomes[goal_index, pair_index]),
                )
            )
            records.append(
                OutcomeRecord(
                    goal_id=goal_id,
                    pair_id=pair_id,
                    model=peer,
                    condition=OTHER,
                    outcome=int(other_outcomes[goal_index, pair_index]),
                )
            )
    return records
