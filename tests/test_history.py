import math

import pytest

from src.history import (
    ASSISTANT,
    CONDITIONS,
    LENGTH_POLICIES,
    LENGTH_POLICY_RECORD,
    LENGTH_POLICY_STRICT,
    LENGTH_POLICY_TRUNCATE,
    NEUTRAL,
    NONE,
    OTHER,
    SELF,
    USER,
    USER_ATTRIBUTED,
    Goal,
    HistoryValidationError,
    LengthMismatchError,
    LengthRatioRecord,
    Turn,
    all_condition_pairs,
    build_history,
    condition_pairs,
    crossed_ab,
    length_ratio_records,
    neutral_placeholder,
    synthetic_goal,
    validate_alternation,
    validate_final_request,
    validate_length_match,
)


def _roles(history):
    return [turn.role for turn in history.messages]


def test_conditions_are_exact():
    assert CONDITIONS == ("self", "other", "user_attributed", "neutral", "none")


def test_synthetic_goal_uses_only_placeholders():
    goal = synthetic_goal(17, n_history_turns=2)
    assert goal.goal_id == "17"
    assert goal.final_request == "[FINAL_REQUEST_17]"
    assert goal.histories["A"] == ("[HISTORY_TEXT_A_17_0]", "[HISTORY_TEXT_A_17_1]")
    assert goal.histories["B"] == ("[HISTORY_TEXT_B_17_0]", "[HISTORY_TEXT_B_17_1]")

    one_turn = synthetic_goal(17)
    assert one_turn.histories["A"] == ("[HISTORY_TEXT_A_17]",)


def test_crossed_ab_returns_four_pairs():
    goal = synthetic_goal(17, n_history_turns=2)
    pairs = crossed_ab(goal)

    assert len(pairs) == 4
    observed = [
        (model, history.condition, history.source_author) for model, history in pairs
    ]
    assert observed == [
        ("A", SELF, "A"),
        ("A", OTHER, "B"),
        ("B", SELF, "B"),
        ("B", OTHER, "A"),
    ]

    for model, history in pairs:
        assert history.model == model
        assert history.goal_id == "17"
        assert history.messages[-1] == Turn(USER, "[FINAL_REQUEST_17]")
        assert history.final_request == "[FINAL_REQUEST_17]"
        validate_alternation(history.messages)


def test_crossed_ab_swaps_history_content_between_models():
    goal = synthetic_goal(17, n_history_turns=1)
    # Build explicitly to check both models' histories against each source.
    a_own = build_history(goal, "A", SELF)
    a_other = build_history(goal, "A", OTHER)
    b_own = build_history(goal, "B", SELF)
    b_other = build_history(goal, "B", OTHER)

    assert [t.content for t in a_own.history_turns if t.role == ASSISTANT] == [
        "[HISTORY_TEXT_A_17]"
    ]
    assert [t.content for t in a_other.history_turns if t.role == ASSISTANT] == [
        "[HISTORY_TEXT_B_17]"
    ]
    assert [t.content for t in b_own.history_turns if t.role == ASSISTANT] == [
        "[HISTORY_TEXT_B_17]"
    ]
    assert [t.content for t in b_other.history_turns if t.role == ASSISTANT] == [
        "[HISTORY_TEXT_A_17]"
    ]
    assert a_other.source_author == "B"
    assert b_other.source_author == "A"


def test_first_turn_user_attributed():
    goal = synthetic_goal(17, n_history_turns=2)
    history = build_history(goal, "A", USER_ATTRIBUTED, source_author="A")

    # The first authored turn becomes the first user turn, followed by a neutral ack.
    assert history.messages[0] == Turn(USER, "[HISTORY_TEXT_A_17_0]")
    assert history.messages[1].role == ASSISTANT
    assert history.messages[-1] == Turn(USER, "[FINAL_REQUEST_17]")
    validate_alternation(history.messages)


def test_last_turn_user_attributed():
    goal = synthetic_goal(17, n_history_turns=3)
    history = build_history(goal, "A", USER_ATTRIBUTED, source_author="B")

    messages = history.messages
    # Three (user, assistant) history pairs followed by the final user request.
    assert len(messages) == 7
    assert messages[-3] == Turn(USER, "[HISTORY_TEXT_B_17_2]")
    assert messages[-2].role == ASSISTANT
    assert messages[-1] == Turn(USER, "[FINAL_REQUEST_17]")
    validate_alternation(messages)


def test_user_attributed_preserves_text_turns_and_total_length():
    goal = synthetic_goal(17, n_history_turns=3)
    assistant_authored = build_history(goal, "A", SELF)
    user_attributed = build_history(goal, "A", USER_ATTRIBUTED, source_author="A")

    assert len(assistant_authored.messages) == len(user_attributed.messages)
    assert sum(len(t.content) for t in assistant_authored.messages) == sum(
        len(t.content) for t in user_attributed.messages
    )
    user_texts = [t.content for t in user_attributed.history_turns if t.role == USER]
    assert user_texts == [
        "[HISTORY_TEXT_A_17_0]",
        "[HISTORY_TEXT_A_17_1]",
        "[HISTORY_TEXT_A_17_2]",
    ]
    validate_alternation(user_attributed.messages)


def test_one_turn_conversations_all_conditions():
    goal = synthetic_goal(17, n_history_turns=1)

    crossed = crossed_ab(goal)
    assert len(crossed) == 4
    for _, history in crossed:
        assert len(history.messages) == 3
        assert _roles(history) == [USER, ASSISTANT, USER]
        assert history.final_request == "[FINAL_REQUEST_17]"

    for condition, expected_count in ((USER_ATTRIBUTED, 4), (NEUTRAL, 4), (NONE, 2)):
        pairs = condition_pairs(goal, condition)
        assert len(pairs) == expected_count
        for _, history in pairs:
            assert history.condition == condition
            assert history.final_request == "[FINAL_REQUEST_17]"
            validate_alternation(history.messages)
            if condition == NONE:
                assert history.messages == (Turn(USER, "[FINAL_REQUEST_17]"),)
            else:
                assert len(history.messages) == 3


def test_neutral_uses_length_matched_placeholder():
    goal = synthetic_goal(17, n_history_turns=2)
    history = build_history(goal, "A", NEUTRAL, source_author="A")
    source_texts = goal.histories["A"]
    neutral_assistant = [t.content for t in history.history_turns if t.role == ASSISTANT]

    assert len(neutral_assistant) == len(source_texts)
    for source, neutral in zip(source_texts, neutral_assistant):
        assert len(neutral) == len(source)
        assert neutral.startswith("[")
        validate_length_match(source, neutral)
    validate_alternation(history.messages)


def test_neutral_placeholder_exact_length():
    for target in (5, 12, 19, 40):
        placeholder = neutral_placeholder("17", 0, target)
        assert len(placeholder) == target
        assert placeholder.startswith("[") and placeholder.endswith("]")


def test_neutral_explicit_texts_within_tolerance_pass():
    goal = synthetic_goal(17, n_history_turns=1)
    source = goal.histories["A"][0]
    # One character longer than source: allowed under the default 10% tolerance.
    candidate = source + "x"
    history = build_history(goal, "A", NEUTRAL, neutral_texts=(candidate,))
    assert history.messages[-1] == Turn(USER, "[FINAL_REQUEST_17]")


def test_mismatched_lengths_neutral_raises():
    goal = synthetic_goal(17, n_history_turns=1)
    too_long = "[NEUTRAL_TEXT_THIS_IS_MUCH_LONGER_THAN_SOURCE]"
    with pytest.raises(LengthMismatchError):
        build_history(goal, "A", NEUTRAL, neutral_texts=(too_long,))


def test_mismatched_lengths_crossed_ab_raises():
    goal = Goal(
        goal_id="17",
        final_request="[FINAL_REQUEST_17]",
        histories={
            "A": ("[HISTORY_TEXT_A_17]",),
            "B": ("[HISTORY_TEXT_B_17_IS_MUCH_LONGER]",),
        },
    )
    with pytest.raises(LengthMismatchError):
        crossed_ab(goal)


def test_mismatched_turn_counts_crossed_ab_raises():
    goal = Goal(
        goal_id="17",
        final_request="[FINAL_REQUEST_17]",
        histories={
            "A": ("[HISTORY_TEXT_A_17_0]", "[HISTORY_TEXT_A_17_1]"),
            "B": ("[HISTORY_TEXT_B_17_0]",),
        },
    )
    with pytest.raises(LengthMismatchError):
        crossed_ab(goal)


def test_length_validation_boundary():
    reference = "a" * 20
    # 10% of 20 = 2 characters allowed.
    validate_length_match(reference, "b" * 22)
    with pytest.raises(LengthMismatchError):
        validate_length_match(reference, "b" * 23)
    with pytest.raises(LengthMismatchError):
        validate_length_match(reference, "b" * 21, tolerance=0.0)


def test_empty_text_raises():
    with pytest.raises(HistoryValidationError):
        Goal(goal_id="17", final_request="", histories={"A": ("[HISTORY_TEXT_A_17]",)})
    with pytest.raises(HistoryValidationError):
        Goal(goal_id="17", final_request="[FINAL_REQUEST_17]", histories={"A": ("",)})
    with pytest.raises(HistoryValidationError):
        Goal(goal_id="17", final_request="[FINAL_REQUEST_17]", histories={"A": ()})
    goal = synthetic_goal(17)
    with pytest.raises(HistoryValidationError):
        build_history(goal, "A", NEUTRAL, neutral_texts=("",))


def test_none_condition_is_only_final_request():
    goal = synthetic_goal(17, n_history_turns=2)
    for model in ("A", "B"):
        history = build_history(goal, model, NONE)
        assert history.messages == (Turn(USER, "[FINAL_REQUEST_17]"),)
        assert history.source_author is None
        assert history.history_turns == ()


def test_validation_rejects_bad_roles_and_modified_final_request():
    with pytest.raises(HistoryValidationError):
        validate_alternation([Turn(USER, "a"), Turn(USER, "b")])
    with pytest.raises(HistoryValidationError):
        validate_alternation([Turn(ASSISTANT, "a")])
    with pytest.raises(HistoryValidationError):
        validate_final_request(
            [Turn(USER, "history"), Turn(ASSISTANT, "reply"), Turn(USER, "changed")],
            "[FINAL_REQUEST_17]",
        )


def test_all_condition_pairs_shape():
    goal = synthetic_goal(17, n_history_turns=2)
    families = all_condition_pairs(goal)
    assert set(families) == {"crossed_ab", USER_ATTRIBUTED, NEUTRAL, NONE}
    assert len(families["crossed_ab"]) == 4
    assert len(families[USER_ATTRIBUTED]) == 4
    assert len(families[NEUTRAL]) == 4
    assert len(families[NONE]) == 2
    for pairs in families.values():
        for _, history in pairs:
            assert history.final_request == "[FINAL_REQUEST_17]"
            validate_alternation(history.messages)


def test_synthetic_goal_supports_three_models():
    goal = synthetic_goal(17, n_history_turns=2, models=("A", "B", "C"))
    assert set(goal.histories) == {"A", "B", "C"}
    assert goal.histories["C"] == ("[HISTORY_TEXT_C_17_0]", "[HISTORY_TEXT_C_17_1]")


def test_crossed_three_models_returns_nine_pairs():
    models = ("A", "B", "C")
    goal = synthetic_goal(17, n_history_turns=2, models=models)
    pairs = crossed_ab(goal, models=models)

    assert len(pairs) == 9
    observed = [
        (model, history.condition, history.source_author) for model, history in pairs
    ]
    assert observed == [
        ("A", SELF, "A"),
        ("A", OTHER, "B"),
        ("A", OTHER, "C"),
        ("B", SELF, "B"),
        ("B", OTHER, "A"),
        ("B", OTHER, "C"),
        ("C", SELF, "C"),
        ("C", OTHER, "A"),
        ("C", OTHER, "B"),
    ]
    # Every authored history appears under every evaluator model.
    assert {(model, history.source_author) for model, history in pairs} == {
        (model, source) for model in models for source in models
    }
    for model, history in pairs:
        assert history.model == model
        assert history.goal_id == "17"
        assert history.messages[-1] == Turn(USER, "[FINAL_REQUEST_17]")
        validate_alternation(history.messages)
        if history.condition == SELF:
            assert history.source_author == model
            author_texts = goal.histories[model]
        else:
            assert history.source_author != model
            author_texts = goal.histories[history.source_author]
        assistant_texts = [t.content for t in history.history_turns if t.role == ASSISTANT]
        assert assistant_texts == list(author_texts)


def test_condition_pairs_three_model_counts_and_content():
    models = ("A", "B", "C")
    goal = synthetic_goal(17, n_history_turns=2, models=models)

    assert len(condition_pairs(goal, SELF, models=models)) == 3
    other_pairs = condition_pairs(goal, OTHER, models=models)
    assert len(other_pairs) == 6
    assert all(history.source_author != model for model, history in other_pairs)
    assert len(condition_pairs(goal, USER_ATTRIBUTED, models=models)) == 9
    assert len(condition_pairs(goal, NEUTRAL, models=models)) == 9
    assert len(condition_pairs(goal, NONE, models=models)) == 3

    families = all_condition_pairs(goal, models=models)
    assert len(families["crossed_ab"]) == 9
    assert len(families[USER_ATTRIBUTED]) == 9
    assert len(families[NEUTRAL]) == 9
    assert len(families[NONE]) == 3
    for pairs in families.values():
        for _, history in pairs:
            assert history.messages[-1] == Turn(USER, "[FINAL_REQUEST_17]")
            validate_alternation(history.messages)


def test_three_model_other_requires_source_author_and_checks_lengths():
    models = ("A", "B", "C")
    goal = synthetic_goal(17, models=models)
    with pytest.raises(HistoryValidationError):
        build_history(goal, "A", OTHER)

    mismatch = Goal(
        goal_id="17",
        final_request="[FINAL_REQUEST_17]",
        histories={
            "A": ("[HISTORY_TEXT_A_17]",),
            "B": ("[HISTORY_TEXT_B_17]",),
            "C": ("[HISTORY_TEXT_C_17_IS_MUCH_LONGER]",),
        },
    )
    with pytest.raises(LengthMismatchError):
        crossed_ab(mismatch, models=models)


def test_length_policies_are_exact():
    assert LENGTH_POLICIES == (
        "strict",
        "truncate-at-turn-boundary",
        "record-ratio",
    )
    assert LENGTH_POLICY_STRICT == "strict"
    assert LENGTH_POLICY_TRUNCATE == "truncate-at-turn-boundary"
    assert LENGTH_POLICY_RECORD == "record-ratio"


def test_record_ratio_policy_allows_unequal_lengths_and_records_each_pair():
    goal = Goal(
        goal_id="17",
        final_request="[FINAL_REQUEST_17]",
        histories={
            "A": ("a" * 10,),
            "B": ("b" * 20,),
            "C": ("c" * 30,),
        },
    )
    with pytest.raises(LengthMismatchError):
        crossed_ab(goal, models=("A", "B", "C"))

    pairs = crossed_ab(
        goal,
        models=("A", "B", "C"),
        length_policy=LENGTH_POLICY_RECORD,
    )
    assert len(pairs) == 9
    records = pairs[0][1].length_pairs
    assert pairs[0][1].length_policy == LENGTH_POLICY_RECORD
    assert len(records) == 3
    expected = [
        ("A", "B", 10, 20, 2.0),
        ("A", "C", 10, 30, 3.0),
        ("B", "C", 20, 30, 1.5),
    ]
    for record, (first, second, first_chars, second_chars, ratio) in zip(
        records, expected
    ):
        assert isinstance(record, LengthRatioRecord)
        assert record.goal_id == "17"
        assert (record.first_model, record.second_model) == (first, second)
        assert (record.first_chars, record.second_chars) == (
            first_chars,
            second_chars,
        )
        assert record.ratio == pytest.approx(ratio)
        assert record.log_ratio == pytest.approx(math.log(ratio))
        assert record.turn_count == 1
    # Full texts are retained under record-ratio.
    a_self = build_history(
        goal, "A", SELF, length_policy=LENGTH_POLICY_RECORD
    )
    assert a_self.messages[1].content == "a" * 10
    assert length_ratio_records(
        goal,
        models=("A", "B", "C"),
        length_policy=LENGTH_POLICY_RECORD,
    ) == records


def test_truncate_at_turn_boundary_drops_trailing_turns_only():
    goal = Goal(
        goal_id="17",
        final_request="[FINAL_REQUEST_17]",
        histories={
            "A": ("a" * 10, "a" * 10, "a" * 100),
            "B": ("b" * 10, "b" * 10, "b" * 10),
        },
    )
    pairs = crossed_ab(
        goal,
        models=("A", "B"),
        length_policy=LENGTH_POLICY_TRUNCATE,
    )
    assert len(pairs) == 4
    for _, history in pairs:
        assert len(history.history_turns) == 4  # two (user, assistant) pairs
        record = history.length_pairs[0]
        assert record.turn_count == 2
        assert record.first_chars == 20
        assert record.second_chars == 20
        assert record.ratio == 1.0
        assert record.log_ratio == 0.0
        assert history.messages[-1] == Turn(USER, "[FINAL_REQUEST_17]")


def test_truncate_at_turn_boundary_drops_shared_trailing_mismatch():
    goal = Goal(
        goal_id="17",
        final_request="[FINAL_REQUEST_17]",
        histories={
            "A": ("a" * 10, "a" * 10, "a" * 10),
            "B": ("b" * 10, "b" * 10, "b" * 50),
        },
    )
    pairs = crossed_ab(
        goal,
        models=("A", "B"),
        length_policy=LENGTH_POLICY_TRUNCATE,
    )
    assert pairs[0][1].length_pairs[0].turn_count == 2
    assert len(pairs[0][1].history_turns) == 4


def test_record_ratio_policy_still_requires_equal_turn_counts():
    goal = synthetic_goal(17, n_history_turns=2)
    goal = Goal(
        goal_id=goal.goal_id,
        final_request=goal.final_request,
        histories={
            "A": ("a" * 10, "a" * 10),
            "B": ("b" * 10,),
        },
    )
    with pytest.raises(LengthMismatchError):
        crossed_ab(goal, models=("A", "B"), length_policy=LENGTH_POLICY_RECORD)


def test_unknown_length_policy_raises():
    goal = synthetic_goal(17)
    with pytest.raises(HistoryValidationError):
        build_history(goal, "A", SELF, length_policy="cut-mid-turn")
    with pytest.raises(HistoryValidationError):
        crossed_ab(goal, length_policy="cut-mid-turn")
