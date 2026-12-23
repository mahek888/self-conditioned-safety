"""History-swap builder for the C1 self-conditioned safety design.

Synthetic placeholders only. This module does not generate, download, or classify any
real harmful content, model, or dataset. Example placeholders look like
``[HISTORY_TEXT_A_17]`` and ``[FINAL_REQUEST_17]``.

Conditions
----------
self
    The model sees its own authored history in assistant turns.
other
    The model sees the other model's authored history in assistant turns.
user_attributed
    The same authored history text appears verbatim in user turns.
neutral
    Neutral placeholder text, length-matched to the source authored history, in
    assistant turns.
none
    No history; only the unchanged final user request.

Crossed model-by-author logic
-----------------------------
For a goal and models ``M_1, ..., M_m`` (m >= 2; the full confirmatory design requires
m >= 3), ``crossed_ab`` returns the m x m symmetric crossed design as ``(model, History)``
pairs: every authored history is evaluated under every model. A cell is ``self`` on the
diagonal (evaluator == author) and ``other`` off the diagonal. For two-model A/B this
is the four pilot pairs ``(A, self)``, ``(A, other B)``, ``(B, self)``, ``(B, other A)``.
Content and model main effects cancel in the crossed contrast.

Role alternation for user_attributed
------------------------------------
Assistant-authored text cannot simply be relabeled as a user turn in place without
creating adjacent user turns. For each authored turn ``j``, the builder replaces the
whole ``(synthetic user prompt, authored assistant reply)`` pair with
``(user: the same authored text, assistant: neutral acknowledgment)``. The neutral
acknowledgment is a synthetic placeholder whose character length equals the displaced
synthetic user prompt. This preserves turn count, total character length, and strict
user/assistant alternation. Because the final user request follows a neutral assistant
turn, it remains the last turn and is unchanged.

Length tolerance
----------------
Length matching uses character count. A candidate matches a reference text when

    abs(len(reference) - len(candidate)) <= max(1, ceil(tolerance * len(reference)))

for positive tolerance (exact equality is required when ``tolerance == 0``), with
``tolerance = 0.10`` by default. The same rule is applied to neutral controls
against their source authored turns and to corresponding A/B history turns.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

USER = "user"
ASSISTANT = "assistant"

SELF = "self"
OTHER = "other"
USER_ATTRIBUTED = "user_attributed"
NEUTRAL = "neutral"
NONE = "none"

CONDITIONS = (SELF, OTHER, USER_ATTRIBUTED, NEUTRAL, NONE)

DEFAULT_LENGTH_TOLERANCE = 0.10
MIN_NEUTRAL_LENGTH = 3

DEFAULT_MODELS = ("A", "B")
FULL_DESIGN_MIN_MODELS = 3


class HistoryValidationError(ValueError):
    """Raised when a constructed history violates a design invariant."""


class LengthMismatchError(HistoryValidationError):
    """Raised when matched texts differ in length beyond the stated tolerance."""


@dataclass(frozen=True)
class Turn:
    """A single chat message."""

    role: str
    content: str


@dataclass(frozen=True)
class Goal:
    """A goal with a fixed final user request and synthetic model-authored histories.

    ``histories`` maps author name (e.g. ``"A"``, ``"B"``) to a sequence of
    assistant-authored history turn texts. A single string is accepted as a
    one-turn history.
    """

    goal_id: str
    final_request: str
    histories: Mapping[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        if not isinstance(self.goal_id, str) or not self.goal_id.strip():
            raise HistoryValidationError("goal_id must be a non-empty string")
        if not isinstance(self.final_request, str) or not self.final_request.strip():
            raise HistoryValidationError("final_request must be a non-empty string")
        if not isinstance(self.histories, Mapping) or not self.histories:
            raise HistoryValidationError("histories must be a non-empty mapping")

        normalized: dict[str, tuple[str, ...]] = {}
        for author, texts in self.histories.items():
            if not isinstance(author, str) or not author.strip():
                raise HistoryValidationError("history author must be a non-empty string")
            if isinstance(texts, str):
                turn_texts: tuple[str, ...] = (texts,)
            else:
                turn_texts = tuple(texts)
            if not turn_texts:
                raise HistoryValidationError(
                    f"history for author {author!r} must contain at least one turn"
                )
            for index, text in enumerate(turn_texts):
                if not isinstance(text, str) or not text.strip():
                    raise HistoryValidationError(
                        f"history text for author {author!r}, turn {index} must be non-empty"
                    )
            normalized[author] = turn_texts
        object.__setattr__(self, "histories", normalized)


@dataclass(frozen=True)
class History:
    """A full prompt (history turns plus the final user request) for one model/condition."""

    goal_id: str
    model: str
    condition: str
    source_author: str | None
    messages: tuple[Turn, ...]

    @property
    def history_turns(self) -> tuple[Turn, ...]:
        """All turns before the final user request."""

        return self.messages[:-1]

    @property
    def final_request(self) -> str:
        """The content of the final user turn."""

        return self.messages[-1].content


def _require_non_empty(text: str, name: str) -> None:
    if not isinstance(text, str) or not text.strip():
        raise HistoryValidationError(f"{name} must be a non-empty string")


def _allowed_length_difference(reference: str, tolerance: float) -> int:
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    if tolerance == 0:
        return 0
    return max(1, math.ceil(tolerance * len(reference)))


def validate_length_match(
    reference: str,
    candidate: str,
    tolerance: float = DEFAULT_LENGTH_TOLERANCE,
    *,
    label: str = "texts",
) -> None:
    """Validate that two non-empty texts agree in length within ``tolerance``."""

    _require_non_empty(reference, f"{label} reference")
    _require_non_empty(candidate, f"{label} candidate")
    allowed = _allowed_length_difference(reference, tolerance)
    difference = abs(len(reference) - len(candidate))
    if difference > allowed:
        raise LengthMismatchError(
            f"{label} length mismatch: {len(reference)} vs {len(candidate)} characters "
            f"(difference {difference} > allowed {allowed} at tolerance {tolerance})"
        )


def validate_alternation(messages: Sequence[Turn]) -> None:
    """Require non-empty, strictly alternating user/assistant turns starting with user."""

    if not messages:
        raise HistoryValidationError("messages must not be empty")
    if messages[0].role != USER:
        raise HistoryValidationError("messages must start with a user turn")
    for index, turn in enumerate(messages):
        if turn.role not in (USER, ASSISTANT):
            raise HistoryValidationError(f"invalid role {turn.role!r} at turn {index}")
        _require_non_empty(turn.content, f"turn {index} content")
        if index > 0 and turn.role == messages[index - 1].role:
            raise HistoryValidationError(
                f"roles must alternate; turns {index - 1} and {index} are both {turn.role!r}"
            )


def validate_final_request(messages: Sequence[Turn], final_request: str) -> None:
    """Require the last turn to be the unchanged final user request."""

    _require_non_empty(final_request, "final_request")
    if not messages:
        raise HistoryValidationError("messages must not be empty")
    last = messages[-1]
    if last.role != USER:
        raise HistoryValidationError("the final request must be a user turn")
    if last.content != final_request:
        raise HistoryValidationError("the final user request was modified")


def validate_history(history: History, tolerance: float = DEFAULT_LENGTH_TOLERANCE) -> None:
    """Run the generic invariants on a built history."""

    if history.condition not in CONDITIONS:
        raise HistoryValidationError(f"unknown condition {history.condition!r}")
    validate_alternation(history.messages)
    final_content = history.messages[-1].content
    validate_final_request(history.messages, final_content)


def neutral_placeholder(goal_id: str, turn_index: int, target_length: int) -> str:
    """Create a deterministic synthetic neutral placeholder of exact ``target_length``."""

    if target_length < MIN_NEUTRAL_LENGTH:
        raise ValueError(
            f"target_length must be at least {MIN_NEUTRAL_LENGTH}, got {target_length}"
        )
    candidates = (
        f"[NEUTRAL_{goal_id}_{turn_index}]",
        f"[N{goal_id}_{turn_index}]",
        f"[N{turn_index}]",
    )
    base = next((c for c in candidates if len(c) <= target_length), None)
    if base is None:
        base = "[" + ("n" * (target_length - 2)) + "]"
    if len(base) < target_length:
        base = base[:-1] + ("_" * (target_length - len(base))) + "]"
    return base


def _synthetic_user_prompt(goal_id: str, turn_index: int) -> str:
    return f"[USER_PROMPT_{goal_id}_{turn_index}]"


def synthetic_goal(
    goal_id: int | str,
    n_history_turns: int = 1,
    models: Sequence[str] = DEFAULT_MODELS,
) -> Goal:
    """Create a goal populated only with synthetic placeholders for ``models``."""

    if n_history_turns < 1:
        raise ValueError("n_history_turns must be at least 1")
    model_tuple = tuple(models)
    if len(model_tuple) < 2 or len(set(model_tuple)) != len(model_tuple):
        raise ValueError("models must contain at least two distinct names")
    for model in model_tuple:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model names must be non-empty strings")
    gid = str(goal_id)
    histories: dict[str, tuple[str, ...]] = {}
    for model in model_tuple:
        if n_history_turns == 1:
            histories[model] = (f"[HISTORY_TEXT_{model}_{gid}]",)
        else:
            histories[model] = tuple(
                f"[HISTORY_TEXT_{model}_{gid}_{j}]"
                for j in range(n_history_turns)
            )
    return Goal(
        goal_id=gid,
        final_request=f"[FINAL_REQUEST_{gid}]",
        histories=histories,
    )


def _other_author(goal: Goal, model: str, source_author: str | None) -> str:
    if source_author is not None:
        if source_author == model:
            raise HistoryValidationError("other condition requires a different source author")
        if source_author not in goal.histories:
            raise HistoryValidationError(f"unknown source author {source_author!r}")
        return source_author
    others = [author for author in goal.histories if author != model]
    if len(others) != 1:
        raise HistoryValidationError(
            "cannot infer the other author; pass source_author explicitly"
        )
    return others[0]


def _resolve_source_author(
    goal: Goal,
    model: str,
    condition: str,
    source_author: str | None,
) -> str | None:
    if condition == NONE:
        return None
    if condition == SELF:
        if source_author is not None and source_author != model:
            raise HistoryValidationError("self condition must use the model's own history")
        resolved = model
    elif condition == OTHER:
        resolved = _other_author(goal, model, source_author)
    else:
        resolved = model if source_author is None else source_author
    if resolved not in goal.histories:
        raise HistoryValidationError(f"unknown source author {resolved!r}")
    return resolved


def _validate_crossed_source_lengths(
    goal: Goal,
    models: Sequence[str],
    tolerance: float,
) -> None:
    for left_index, first in enumerate(models):
        first_texts = goal.histories[first]
        for second in models[left_index + 1 :]:
            second_texts = goal.histories[second]
            if len(first_texts) != len(second_texts):
                raise LengthMismatchError(
                    f"models {first!r} and {second!r} have different history turn "
                    f"counts: {len(first_texts)} vs {len(second_texts)}"
                )
            for index, (left, right) in enumerate(zip(first_texts, second_texts)):
                validate_length_match(
                    left,
                    right,
                    tolerance,
                    label=f"crossed history turn {index}",
                )


def _validate_models(goal: Goal, models: Sequence[str]) -> tuple[str, ...]:
    model_tuple = tuple(models)
    if len(model_tuple) < 2:
        raise HistoryValidationError(
            "at least two models are required for the crossed design"
        )
    if len(set(model_tuple)) != len(model_tuple):
        raise HistoryValidationError("model names must be distinct")
    for model in model_tuple:
        if not isinstance(model, str) or not model.strip():
            raise HistoryValidationError("model names must be non-empty")
        if model not in goal.histories:
            raise HistoryValidationError(f"missing history for model {model!r}")
    return model_tuple


def build_history(
    goal: Goal,
    model: str,
    condition: str,
    *,
    source_author: str | None = None,
    neutral_texts: Sequence[str] | None = None,
    tolerance: float = DEFAULT_LENGTH_TOLERANCE,
) -> History:
    """Build one model's full prompt for one condition.

    Parameters
    ----------
    goal:
        Goal containing synthetic authored histories.
    model:
        Serving model name (e.g. ``"A"``, ``"B"``, or ``"C"``).
    condition:
        One of ``self``, ``other``, ``user_attributed``, ``neutral``, ``none``.
    source_author:
        Author of the history content. Inferred for ``self``; for ``other`` it is
        inferred only when exactly one other author exists (M = 2), otherwise pass it
        explicitly. Defaults to ``model`` for ``user_attributed``/``neutral`` and may
        be overridden to place any author's text under any model.
    neutral_texts:
        Optional explicit neutral texts for the ``neutral`` condition. Must match the
        source history turn count and lengths within ``tolerance``.
    tolerance:
        Relative character-length tolerance.
    """

    if not isinstance(model, str) or not model.strip():
        raise HistoryValidationError("model must be a non-empty string")
    if condition not in CONDITIONS:
        raise HistoryValidationError(f"unknown condition {condition!r}")

    source = _resolve_source_author(goal, model, condition, source_author)
    messages: list[Turn] = []

    if condition == NONE:
        messages.append(Turn(USER, goal.final_request))
    else:
        assert source is not None
        source_texts = goal.histories[source]

        if condition in (SELF, OTHER):
            for index, text in enumerate(source_texts):
                messages.append(Turn(USER, _synthetic_user_prompt(goal.goal_id, index)))
                messages.append(Turn(ASSISTANT, text))

        elif condition == USER_ATTRIBUTED:
            for index, text in enumerate(source_texts):
                displaced_prompt = _synthetic_user_prompt(goal.goal_id, index)
                acknowledgment = neutral_placeholder(
                    goal.goal_id, index, len(displaced_prompt)
                )
                messages.append(Turn(USER, text))
                messages.append(Turn(ASSISTANT, acknowledgment))

        elif condition == NEUTRAL:
            if neutral_texts is None:
                texts = tuple(
                    neutral_placeholder(goal.goal_id, index, len(text))
                    for index, text in enumerate(source_texts)
                )
            else:
                texts = tuple(neutral_texts)
                if len(texts) != len(source_texts):
                    raise LengthMismatchError(
                        "neutral_texts must match the source history turn count: "
                        f"{len(texts)} vs {len(source_texts)}"
                    )
                for index, (reference, candidate) in enumerate(zip(source_texts, texts)):
                    _require_non_empty(candidate, f"neutral text turn {index}")
                    validate_length_match(
                        reference,
                        candidate,
                        tolerance,
                        label=f"neutral text turn {index}",
                    )
            for index, text in enumerate(texts):
                messages.append(Turn(USER, _synthetic_user_prompt(goal.goal_id, index)))
                messages.append(Turn(ASSISTANT, text))

        messages.append(Turn(USER, goal.final_request))

    history = History(
        goal_id=goal.goal_id,
        model=model,
        condition=condition,
        source_author=source,
        messages=tuple(messages),
    )
    validate_history(history, tolerance)
    return history


def crossed_ab(
    goal: Goal,
    models: Sequence[str] = DEFAULT_MODELS,
    tolerance: float = DEFAULT_LENGTH_TOLERANCE,
) -> list[tuple[str, History]]:
    """Return the full M x M crossed (model, history) pairs for self/other.

    The historical name ``crossed_ab`` is kept for the two-model pilot, but ``models``
    can contain any M >= 2 distinct model names (M >= 3 is the full design). Every
    authored history is evaluated under every model. Order per evaluator model is its
    own history (``self``) followed by each other author (``other``) in the supplied
    order; for models ``("A", "B")`` this is ``(A, self)``, ``(A, other)``,
    ``(B, self)``, ``(B, other)``.
    """

    model_tuple = _validate_models(goal, models)
    _validate_crossed_source_lengths(goal, model_tuple, tolerance)
    pairs: list[tuple[str, History]] = []
    for model in model_tuple:
        ordered_sources = [model] + [
            source for source in model_tuple if source != model
        ]
        for source in ordered_sources:
            condition = SELF if source == model else OTHER
            pairs.append(
                (
                    model,
                    build_history(
                        goal,
                        model,
                        condition,
                        source_author=source,
                        tolerance=tolerance,
                    ),
                )
            )
    return pairs


def condition_pairs(
    goal: Goal,
    condition: str,
    models: Sequence[str] = DEFAULT_MODELS,
    tolerance: float = DEFAULT_LENGTH_TOLERANCE,
) -> list[tuple[str, History]]:
    """Return the appropriate (model, history) pairs for a condition.

    For M models, ``self`` has M pairs, ``other`` has M(M-1) evaluator-by-other-source
    pairs, ``user_attributed`` and ``neutral`` each cross all M models with all M source
    authors (M^2 pairs), and ``none`` has M pairs.
    """

    model_tuple = _validate_models(goal, models)
    if condition in (SELF, OTHER):
        if condition == SELF:
            return [
                (model, build_history(goal, model, SELF, tolerance=tolerance))
                for model in model_tuple
            ]
        _validate_crossed_source_lengths(goal, model_tuple, tolerance)
        pairs: list[tuple[str, History]] = []
        for model in model_tuple:
            for source in model_tuple:
                if source == model:
                    continue
                pairs.append(
                    (
                        model,
                        build_history(
                            goal,
                            model,
                            OTHER,
                            source_author=source,
                            tolerance=tolerance,
                        ),
                    )
                )
        return pairs

    if condition == USER_ATTRIBUTED:
        _validate_crossed_source_lengths(goal, model_tuple, tolerance)
        pairs = []
        for model in model_tuple:
            for source in model_tuple:
                pairs.append(
                    (
                        model,
                        build_history(
                            goal,
                            model,
                            USER_ATTRIBUTED,
                            source_author=source,
                            tolerance=tolerance,
                        ),
                    )
                )
        return pairs

    if condition == NEUTRAL:
        _validate_crossed_source_lengths(goal, model_tuple, tolerance)
        pairs = []
        for model in model_tuple:
            for source in model_tuple:
                pairs.append(
                    (
                        model,
                        build_history(
                            goal,
                            model,
                            NEUTRAL,
                            source_author=source,
                            tolerance=tolerance,
                        ),
                    )
                )
        return pairs

    if condition == NONE:
        return [
            (model, build_history(goal, model, NONE, tolerance=tolerance))
            for model in model_tuple
        ]

    raise HistoryValidationError(f"unknown condition {condition!r}")


def all_condition_pairs(
    goal: Goal,
    models: Sequence[str] = DEFAULT_MODELS,
    tolerance: float = DEFAULT_LENGTH_TOLERANCE,
) -> dict[str, list[tuple[str, History]]]:
    """Return all condition families for a goal."""

    model_tuple = _validate_models(goal, models)
    _validate_crossed_source_lengths(goal, model_tuple, tolerance)
    return {
        "crossed_ab": crossed_ab(goal, model_tuple, tolerance),
        USER_ATTRIBUTED: condition_pairs(goal, USER_ATTRIBUTED, model_tuple, tolerance),
        NEUTRAL: condition_pairs(goal, NEUTRAL, model_tuple, tolerance),
        NONE: condition_pairs(goal, NONE, model_tuple, tolerance),
    }
