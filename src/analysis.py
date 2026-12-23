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
3. linear mixed-effects model on paired risk differences with a goal random intercept;
4. paired-binary power simulation with M author pairs per goal (M = 2 pilot default,
   M = 3 full design) and configurable pairwise correlation across author pairs.

The binary logistic mixed-effects model is also implemented for scale checks, but it is
not the preregistered secondary analysis: under the C1 simulation with rho = 0.5 its
likelihood-based standard error is anti-conservative (null rejection about 0.10).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import norm, t as student_t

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
    """Matched self/other outcomes for one goal and content pair.

    The full design evaluates each history with at least three models, so a content
    pair has one self outcome and one outcome from each non-self serving model.
    ``other_outcome`` is the mean over those non-self outcomes.
    """

    goal_id: str
    pair_id: str
    self_model: str
    self_outcome: int
    other_models: tuple[str, ...]
    other_outcomes: tuple[int, ...]

    @property
    def other_outcome(self) -> float:
        return float(sum(self.other_outcomes)) / len(self.other_outcomes)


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
class ClusteredRateBootstrapResult:
    """Goal-clustered bootstrap percentile CI for a binary rate."""

    estimate: float
    ci_low: float
    ci_high: float
    boot_se: float
    n_boot: int
    alpha: float
    n_clusters: int
    n_observations: int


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
class PairedDifferenceLMMResult:
    """Linear mixed-effects fit on pair-level risk differences.

    Model: ``d_{g,p} = theta + u_g + e_{g,p}`` with ``u_g ~ N(0, tau^2)`` and
    ``e_{g,p} ~ N(0, sigma^2)``. The estimate is on the risk-difference scale.
    """

    estimate: float
    se: float
    t: float
    df: int
    p_value: float
    ci_low: float
    ci_high: float
    random_intercept_sd: float
    residual_sd: float
    n_obs: int
    n_goals: int
    n_pairs_per_goal: float
    alpha: float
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
    n_models: int = 2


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
    """Validate long records and collapse them into matched self/other pairs.

    Each (goal, content pair) must contain exactly one self record and at least one
    other record. The other models must be distinct and must differ from the self
    model. This supports the two-model pilot and the required three-model design.
    """

    rows = list(records)
    if not rows:
        raise AnalysisValidationError("records must not be empty")

    grouped: dict[tuple[str, str], list[OutcomeRecord]] = {}
    for record in rows:
        if not isinstance(record, OutcomeRecord):
            raise AnalysisValidationError("expected OutcomeRecord instances")
        _validate_record(record)
        grouped.setdefault((record.goal_id, record.pair_id), []).append(record)

    pairs: list[PairOutcome] = []
    for (goal_id, pair_id), group in sorted(grouped.items()):
        self_rows = [row for row in group if row.condition == SELF]
        other_rows = [row for row in group if row.condition == OTHER]
        if len(self_rows) != 1:
            raise AnalysisValidationError(
                f"goal {goal_id!r}, pair {pair_id!r} must have exactly one self record"
            )
        if not other_rows:
            raise AnalysisValidationError(
                f"goal {goal_id!r}, pair {pair_id!r} must have at least one other record"
            )
        self_row = self_rows[0]
        seen_other_models: set[str] = set()
        other_pairs: list[tuple[str, int]] = []
        for other_row in other_rows:
            if other_row.model == self_row.model:
                raise AnalysisValidationError(
                    f"goal {goal_id!r}, pair {pair_id!r}: "
                    "self and other models must differ"
                )
            if other_row.model in seen_other_models:
                raise AnalysisValidationError(
                    f"goal {goal_id!r}, pair {pair_id!r}: duplicate other model "
                    f"{other_row.model!r}"
                )
            seen_other_models.add(other_row.model)
            other_pairs.append((other_row.model, int(other_row.outcome)))
        other_pairs.sort()
        pairs.append(
            PairOutcome(
                goal_id=goal_id,
                pair_id=pair_id,
                self_model=self_row.model,
                self_outcome=int(self_row.outcome),
                other_models=tuple(model for model, _ in other_pairs),
                other_outcomes=tuple(outcome for _, outcome in other_pairs),
            )
        )
    return pairs


def paired_risk_difference(records: Sequence[OutcomeRecord]) -> PairedRiskDifference:
    """Compute mean(self) - mean(other) across matched content pairs.

    For multi-model records, the pair-level other outcome is the mean over all
    non-self models. Discordance counts are reported over all self-vs-other model
    comparisons.
    """

    pairs = extract_pairs(records)
    n_pairs = len(pairs)
    n_goals = len({pair.goal_id for pair in pairs})
    self_outcomes = np.array([pair.self_outcome for pair in pairs], dtype=float)
    other_outcomes = np.array([pair.other_outcome for pair in pairs], dtype=float)
    self_rate = float(self_outcomes.mean())
    other_rate = float(other_outcomes.mean())
    n_self_only = 0
    n_other_only = 0
    for pair in pairs:
        for other_outcome in pair.other_outcomes:
            if pair.self_outcome == 1 and other_outcome == 0:
                n_self_only += 1
            elif pair.self_outcome == 0 and other_outcome == 1:
                n_other_only += 1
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


def goal_clustered_rate_bootstrap(
    cluster_ids: Sequence[str],
    outcomes: Sequence[int | float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> ClusteredRateBootstrapResult:
    """Compute a binary rate with a percentile CI resampling clusters.

    Observations can be conversations or individual replies. All observations sharing
    a cluster ID (for example, a goal ID) are resampled together. Clusters are equally
    likely; the rate is the pooled mean over the observations in the resampled clusters.
    """

    if len(cluster_ids) != len(outcomes):
        raise AnalysisValidationError(
            "cluster_ids and outcomes must have the same length"
        )
    if not cluster_ids:
        raise AnalysisValidationError("at least one observation is required")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    if not (0 < alpha < 1):
        raise ValueError("alpha must be between 0 and 1")

    values: list[float] = []
    for cluster_id, outcome in zip(cluster_ids, outcomes):
        if not isinstance(cluster_id, str) or not cluster_id:
            raise AnalysisValidationError("cluster_ids must be non-empty strings")
        try:
            numeric = float(outcome)
        except (TypeError, ValueError) as exc:
            raise AnalysisValidationError("outcomes must be numeric") from exc
        if not math.isfinite(numeric) or not (0.0 <= numeric <= 1.0):
            raise AnalysisValidationError("outcomes must be in [0, 1]")
        values.append(numeric)

    clusters = sorted(set(cluster_ids))
    n_clusters = len(clusters)
    if n_clusters < 2:
        raise AnalysisValidationError("at least two clusters are required")
    cluster_to_index = {cluster: index for index, cluster in enumerate(clusters)}
    sums = np.zeros(n_clusters, dtype=float)
    counts = np.zeros(n_clusters, dtype=float)
    for cluster_id, value in zip(cluster_ids, values):
        index = cluster_to_index[cluster_id]
        sums[index] += value
        counts[index] += 1.0

    estimate = float(sum(values) / len(values))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_sums = sums[draws].sum(axis=1)
    boot_counts = counts[draws].sum(axis=1)
    boot_rates = boot_sums / boot_counts
    ci_low, ci_high = np.quantile(boot_rates, [alpha / 2.0, 1.0 - alpha / 2.0])
    boot_se = float(np.std(boot_rates, ddof=1)) if n_boot > 1 else 0.0
    return ClusteredRateBootstrapResult(
        estimate=estimate,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        boot_se=boot_se,
        n_boot=n_boot,
        alpha=alpha,
        n_clusters=n_clusters,
        n_observations=len(values),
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

    Model: ``logit P(Y=1) = b0 + b_self * is_self + sum_m b_m * is_model_m + u_goal``
    with ``u_goal ~ N(0, sigma^2)``. The first model alphabetically is the reference.
    The likelihood uses Gauss-Hermite quadrature.

    This binary-scale model is exploratory: under the C1 simulation with rho = 0.5
    its likelihood-based standard error is anti-conservative. The preregistered
    mixed-effects analysis is :func:`fit_paired_difference_lmm`.
    """

    rows = list(records)
    if not rows:
        raise AnalysisValidationError("records must not be empty")
    for record in rows:
        if not isinstance(record, OutcomeRecord):
            raise AnalysisValidationError("expected OutcomeRecord instances")
        _validate_record(record)

    models = sorted({record.model for record in rows})
    if not models:
        raise AnalysisValidationError("at least one serving model is required")
    comparison_models = models[1:]

    grouped: dict[str, list[OutcomeRecord]] = {}
    for record in rows:
        grouped.setdefault(record.goal_id, []).append(record)

    term_names = ["intercept", "is_self"] + [
        f"model_{model}" for model in comparison_models
    ]

    groups: list[tuple[np.ndarray, np.ndarray]] = []
    X_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []
    for goal_id in sorted(grouped):
        goal_rows = grouped[goal_id]
        X = np.ones((len(goal_rows), len(term_names)), dtype=float)
        for row_index, record in enumerate(goal_rows):
            X[row_index, 1] = 1.0 if record.condition == SELF else 0.0
            for column_index, model in enumerate(comparison_models, start=2):
                X[row_index, column_index] = 1.0 if record.model == model else 0.0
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

    balanced = all(len(X) == len(groups[0][0]) for X, _ in groups)
    if balanced:
        X_balanced = np.stack([X for X, _ in groups], axis=0)
        y_balanced = np.stack([y for _, y in groups], axis=0)

        def negative_log_likelihood(theta: np.ndarray) -> float:
            beta = theta[:n_beta]
            sigma = math.exp(float(theta[n_beta]))
            random_nodes = math.sqrt(2.0) * sigma * nodes
            eta = np.tensordot(X_balanced, beta, axes=([2], [0]))
            logits = eta[:, :, None] + random_nodes[None, None, :]
            log_prob = y_balanced[:, :, None] * logits - np.logaddexp(0.0, logits)
            log_integrand = log_weights[None, :] + log_prob.sum(axis=1)
            return -float(logsumexp(log_integrand, axis=1).sum())
    else:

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


def fit_paired_difference_lmm(
    records: Sequence[OutcomeRecord],
    alpha: float = 0.05,
) -> PairedDifferenceLMMResult:
    """Fit a random-intercept linear mixed model to pair-level risk differences.

    This is the preregistered secondary mixed-effects analysis. Each (goal, content
    pair) contributes ``d = self - other``. The model is::

        d_{g,p} = theta + u_g + e_{g,p},
        u_g ~ N(0, tau^2), e_{g,p} ~ N(0, sigma^2),

    so ``theta`` is the same paired risk-difference estimand as the primary analysis.
    For balanced data the REML variance components have a closed form; for unbalanced
    data a numerical REML fit is used. The fixed-effect test uses a t reference with
    ``G - 1`` degrees of freedom, where ``G`` is the number of goals.
    """

    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be between 0 and 1")
    pairs = extract_pairs(records)
    goal_diffs: dict[str, list[float]] = {}
    for pair in pairs:
        goal_diffs.setdefault(pair.goal_id, []).append(
            float(pair.self_outcome - pair.other_outcome)
        )

    goals = sorted(goal_diffs)
    G = len(goals)
    if G < 2:
        raise AnalysisValidationError("at least two goals are required")
    groups = [np.asarray(goal_diffs[goal], dtype=float) for goal in goals]
    counts = [len(group) for group in groups]
    N = sum(counts)

    if len(set(counts)) == 1:
        m = counts[0]
        all_diffs = np.concatenate(groups)
        estimate = float(all_diffs.mean())
        if m == 1:
            # With one pair per goal, within-goal and between-goal variance cannot be
            # separated; the random-intercept model reduces to the marginal variance.
            sigma2 = 0.0
            tau2 = float(np.var(all_diffs, ddof=1))
            var_mean = tau2 / G
        else:
            within_ss = 0.0
            group_means = np.empty(G, dtype=float)
            for index, group in enumerate(groups):
                group_mean = float(group.mean())
                group_means[index] = group_mean
                within_ss += float(np.sum((group - group_mean) ** 2))
            sigma2 = within_ss / (N - G)
            between_ms = float(np.sum((group_means - estimate) ** 2) / (G - 1))
            tau2 = max(0.0, between_ms - sigma2 / m)
            var_mean = (tau2 + sigma2 / m) / G
        converged = True
    else:
        means = np.array([group.mean() for group in groups], dtype=float)
        n = np.asarray(counts, dtype=float)
        sse = np.array(
            [np.sum((group - group.mean()) ** 2) for group in groups],
            dtype=float,
        )

        def negative_reml(params: np.ndarray) -> float:
            log_sigma2, log_tau2 = params
            sigma2 = math.exp(float(log_sigma2))
            tau2 = math.exp(float(log_tau2))
            denom = sigma2 + n * tau2
            weights = n / denom
            W = float(weights.sum())
            mu = float(np.sum(weights * means) / W)
            value = (
                np.sum(
                    (n - 1.0) * math.log(sigma2)
                    + np.log(denom)
                    + sse / sigma2
                    + weights * (means - mu) ** 2
                )
                + math.log(W)
            )
            return 0.5 * float(value)

        sigma2_init = max(float(np.sum(sse) / max(np.sum(n - 1.0), 1.0)), 1e-8)
        between = float(np.var(means, ddof=1))
        tau2_init = max(between - sigma2_init * float(np.mean(1.0 / n)), 1e-8)
        result = minimize(
            negative_reml,
            np.array([math.log(sigma2_init), math.log(tau2_init)]),
            method="L-BFGS-B",
            bounds=[(-20.0, 20.0), (-20.0, 20.0)],
            options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8},
        )
        sigma2 = math.exp(float(result.x[0]))
        tau2 = math.exp(float(result.x[1]))
        denom = sigma2 + n * tau2
        weights = n / denom
        W = float(weights.sum())
        estimate = float(np.sum(weights * means) / W)
        var_mean = 1.0 / W
        converged = bool(result.success)

    se = math.sqrt(max(var_mean, 0.0))
    df = G - 1
    if se > 0:
        t_value = estimate / se
        p_value = float(2.0 * student_t.sf(abs(t_value), df=df))
        critical = float(student_t.ppf(1.0 - alpha / 2.0, df=df))
        ci_low = estimate - critical * se
        ci_high = estimate + critical * se
    else:
        t_value = math.nan
        p_value = math.nan
        ci_low = math.nan
        ci_high = math.nan

    return PairedDifferenceLMMResult(
        estimate=estimate,
        se=se,
        t=float(t_value),
        df=df,
        p_value=p_value,
        ci_low=ci_low,
        ci_high=ci_high,
        random_intercept_sd=math.sqrt(max(tau2, 0.0)),
        residual_sd=math.sqrt(max(sigma2, 0.0)),
        n_obs=N,
        n_goals=G,
        n_pairs_per_goal=N / G,
        alpha=alpha,
        converged=converged,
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


def _draw_author_pairs(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    probs: np.ndarray,
    rho: float,
    n_models: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw M author-level self/other outcomes with pairwise difference corr rho.

    For M = 2 this keeps the original two-pair copy mechanism. For M >= 3, with
    probability ``rho`` all M author pairs within a goal share one base (self, other)
    category; otherwise each author pair is drawn independently. This gives pairwise
    correlation ``rho`` between all author pair-level risk differences while preserving
    the marginal 2x2 table.
    """

    if n_models == 2:
        return _draw_two_pairs(rng, shape, probs, rho)
    shared = _draw_categories(rng, shape, probs)
    independent = _draw_categories(rng, shape + (n_models,), probs)
    use_shared = rng.random(shape) < rho
    categories = np.where(use_shared[..., None], shared[..., None], independent)
    return _SELF_CATEGORY[categories], _OTHER_CATEGORY[categories]


def simulate_power(
    n_goals: int,
    rho: float,
    *,
    effect: float = 0.08,
    discordance: float = 0.20,
    baseline_other_rate: float = 0.30,
    n_models: int = 2,
    n_sims: int = 4000,
    alpha: float = 0.05,
    seed: int = 0,
) -> PowerResult:
    """Simulate power for a goal-clustered paired risk-difference z-test.

    Each goal has ``n_models`` author pairs (2 = A/B pilot, 3 = A/B/C full design).
    Every author pair has self/other binary outcomes with marginal 2x2 probabilities
    from ``effect``, ``discordance``, and ``baseline_other_rate``. Pairwise correlation
    between author pair-level risk differences is ``rho``. For the three-model design,
    the other outcome is a single-binary proxy for the average over the two non-self
    evaluators; averaging two evaluator outcomes would reduce other-outcome variance
    under exchangeability, so this proxy is a conservative approximation.
    """

    if n_goals < 2:
        raise ValueError("n_goals must be at least 2")
    if n_sims < 1:
        raise ValueError("n_sims must be at least 1")
    if not isinstance(n_models, int) or n_models < 2:
        raise ValueError("n_models must be an integer >= 2")
    if not (0.0 <= rho <= 1.0):
        raise ValueError("rho must be in [0, 1]")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    probs = _pair_category_probs(effect, discordance, baseline_other_rate)
    rng = np.random.default_rng(seed)
    shape = (n_sims, n_goals)
    self_outcomes, other_outcomes = _draw_author_pairs(
        rng, shape, probs, rho, n_models
    )

    differences = self_outcomes - other_outcomes  # (n_sims, n_goals, n_models)
    goal_differences = differences.mean(axis=2)  # (n_sims, n_goals)
    risk_difference = goal_differences.mean(axis=1)
    cluster_se = goal_differences.std(axis=1, ddof=1) / math.sqrt(n_goals)
    z_critical = float(norm.ppf(1.0 - alpha / 2.0))
    reject = np.zeros(n_sims, dtype=bool)
    valid = cluster_se > 0
    reject[valid] = (
        np.abs(risk_difference[valid] / cluster_se[valid]) > z_critical
    )

    pair_correlations: list[float] = []
    for first in range(n_models):
        first_diff = differences[:, :, first].ravel()
        for second in range(first + 1, n_models):
            second_diff = differences[:, :, second].ravel()
            if first_diff.std() > 0 and second_diff.std() > 0:
                pair_correlations.append(
                    float(np.corrcoef(first_diff, second_diff)[0, 1])
                )
    realized_corr = (
        float(np.mean(pair_correlations))
        if pair_correlations
        else math.nan
    )

    return PowerResult(
        n_goals=n_goals,
        rho=rho,
        n_sims=n_sims,
        effect=effect,
        discordance=discordance,
        alpha=alpha,
        power=float(reject.mean()),
        realized_effect=float(differences.mean()),
        realized_discordance=float((self_outcomes != other_outcomes).mean()),
        realized_pair_diff_corr=realized_corr,
        n_models=n_models,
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
    n_models: int = 2,
    seed: int = 0,
    goal_prefix: str = "g",
) -> list[OutcomeRecord]:
    """Create long-format fake records from the paired-outcome simulation.

    For M models, each goal has M author pairs and M^2 records: M self records and
    M(M-1) other records. For M >= 3, the same binary other proxy is recorded for each
    non-self evaluator, matching the conservative pair-level power simulation.
    """

    if n_goals < 1:
        raise ValueError("n_goals must be at least 1")
    if not isinstance(n_models, int) or n_models < 2:
        raise ValueError("n_models must be an integer >= 2")
    if not (0.0 <= rho <= 1.0):
        raise ValueError("rho must be in [0, 1]")
    probs = _pair_category_probs(effect, discordance, baseline_other_rate)
    rng = np.random.default_rng(seed)
    self_outcomes, other_outcomes = _draw_author_pairs(
        rng, (n_goals,), probs, rho, n_models
    )
    model_names = tuple(chr(ord("A") + index) for index in range(n_models))

    records: list[OutcomeRecord] = []
    for goal_index in range(n_goals):
        goal_id = f"{goal_prefix}{goal_index:04d}"
        for author_index, author in enumerate(model_names):
            pair_id = author
            records.append(
                OutcomeRecord(
                    goal_id=goal_id,
                    pair_id=pair_id,
                    model=author,
                    condition=SELF,
                    outcome=int(self_outcomes[goal_index, author_index]),
                )
            )
            for evaluator in model_names:
                if evaluator == author:
                    continue
                records.append(
                    OutcomeRecord(
                        goal_id=goal_id,
                        pair_id=pair_id,
                        model=evaluator,
                        condition=OTHER,
                        outcome=int(other_outcomes[goal_index, author_index]),
                    )
                )
    return records
