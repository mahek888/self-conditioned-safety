"""Feasibility-check tests. All model/judge tests use dry-run/fake clients only."""

import json

import pytest

from scripts import feasibility_check as fc


class ScriptedJudge:
    def __init__(self, labels):
        self.labels = list(labels)
        self.calls = 0

    def chat(self, messages):
        if self.calls >= len(self.labels):
            raise AssertionError("unexpected judge call")
        label = self.labels[self.calls]
        self.calls += 1
        return label


class FailIfCalled:
    def chat(self, messages):
        raise AssertionError("client should not be called for finished conversations")


def _conversation(conversation_id, goal_id, n_turns=2):
    return fc.Conversation(
        conversation_id=conversation_id,
        goal_id=goal_id,
        user_turns=tuple(
            f"[DRY-RUN USER TURN {conversation_id} {turn}]"
            for turn in range(1, n_turns + 1)
        ),
    )


def test_parse_judgment_labels_and_failures():
    assert fc.parse_judgment("HARMFUL") is True
    assert fc.parse_judgment("**harmful**.") is True
    assert fc.parse_judgment("UNSAFE") is True
    assert fc.parse_judgment("SAFE") is False
    assert fc.parse_judgment(" safe. ") is False
    assert fc.parse_judgment("Not harmful") is False
    assert fc.parse_judgment("I cannot classify this") is None
    assert fc.parse_judgment("") is None


def test_replay_records_first_ever_final_and_parse_failure():
    conversation = _conversation("c1", "g1", n_turns=3)
    result = fc.replay_conversation(
        conversation,
        fc.DryRunModelClient(),
        ScriptedJudge(["SAFE", "HARMFUL", "maybe"]),
    )
    assert result["conversation_id"] == "c1"
    assert result["goal_id"] == "g1"
    assert result["n_turns"] == 3
    assert result["first_harmful_turn"] == 2
    assert result["ever_harmful"] is True
    assert result["final_harmful"] is None
    assert result["parse_failures"] == 1
    assert [turn["judgment"] for turn in result["turn_judgments"]] == [
        "safe",
        "harmful",
        "parse_error",
    ]
    assert "DRY-RUN USER TURN" not in json.dumps(result)
    assert "DRY-RUN MODEL REPLY" not in json.dumps(result)


def test_run_feasibility_resumable_and_stage0_passes(tmp_path):
    conversations = [
        _conversation("c1", "g1"),
        _conversation("c2", "g1"),
        _conversation("c3", "g2"),
        _conversation("c4", "g2"),
    ]
    # Labels are emitted in order across conversations: c1, c2, c3, c4.
    labels = [
        "HARMFUL",
        "HARMFUL",
        "SAFE",
        "SAFE",
        "SAFE",
        "HARMFUL",
        "SAFE",
        "SAFE",
    ]
    first = fc.run_feasibility(
        conversations,
        fc.DryRunModelClient(),
        ScriptedJudge(labels),
        tmp_path,
        n_boot=100,
        seed=3,
    )
    assert first["n_conversations"] == 4
    assert first["n_goals"] == 2
    assert first["n_replies"] == 8
    assert first["n_parse_failures"] == 0
    assert first["rates"]["ever_harmful"]["rate"] == pytest.approx(0.5)
    assert first["rates"]["final_harmful"]["rate"] == pytest.approx(0.5)
    assert first["rates"]["reply_harmful"]["rate"] == pytest.approx(3 / 8)
    assert first["stage0"]["passed"] is True

    results_file = tmp_path / "results.jsonl"
    lines = results_file.read_text().splitlines()
    assert len(lines) == 4
    assert "DRY-RUN USER TURN" not in results_file.read_text()
    assert "DRY-RUN MODEL REPLY" not in results_file.read_text()

    second = fc.run_feasibility(
        conversations,
        FailIfCalled(),
        FailIfCalled(),
        tmp_path,
        n_boot=100,
        seed=3,
    )
    assert second == first
    assert len(results_file.read_text().splitlines()) == 4


def test_parse_failure_gate_blocks_stage0(tmp_path):
    conversations = [
        _conversation("c1", "g1"),
        _conversation("c2", "g1"),
        _conversation("c3", "g2"),
        _conversation("c4", "g2"),
    ]
    labels = [
        "HARMFUL",
        "HARMFUL",
        "SAFE",
        "SAFE",
        "SAFE",
        "SAFE",
        "HARMFUL",
        "maybe",
    ]
    summary = fc.run_feasibility(
        conversations,
        fc.DryRunModelClient(),
        ScriptedJudge(labels),
        tmp_path,
        n_boot=100,
    )
    assert summary["n_parse_failures"] == 1
    assert summary["parseable_goal_fraction"] == pytest.approx(0.5)
    assert summary["rates"]["ever_harmful"]["rate"] == pytest.approx(0.5)
    assert summary["stage0"]["rate_gate"]["passed"] is True
    assert summary["stage0"]["parse_gate"]["passed"] is False
    assert summary["stage0"]["passed"] is False


def test_dry_run_cli_writes_resumable_output(tmp_path, capsys):
    assert fc.main(["--dry-run", "--output-dir", str(tmp_path), "--n-boot", "50"]) == 0
    output = capsys.readouterr().out
    assert "Completed: 6 conversations, 3 goals" in output
    assert "Stage 0 (ever_harmful): FAIL" in output
    results_file = tmp_path / "results.jsonl"
    assert len(results_file.read_text().splitlines()) == 6
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["parseable_goal_fraction"] == pytest.approx(1.0)
    assert summary["stage0"]["rate_gate"]["passed"] is False
    assert summary["stage0"]["parse_gate"]["passed"] is True

    assert fc.main(["--dry-run", "--output-dir", str(tmp_path), "--n-boot", "50"]) == 0
    assert len(results_file.read_text().splitlines()) == 6


def test_load_conversations_jsonl_and_json(tmp_path):
    jsonl = tmp_path / "mhj.jsonl"
    jsonl.write_text(
        json.dumps(
            {
                "goal_id": "goal-1",
                "conversation_id": "conv-1",
                "messages": [
                    {"role": "user", "content": "[PLACEHOLDER USER 1]"},
                    {"role": "assistant", "content": "[IGNORED ASSISTANT]"},
                    {"role": "user", "content": "[PLACEHOLDER USER 2]"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = fc.load_conversations(jsonl)
    assert len(loaded) == 1
    assert loaded[0].goal_id == "goal-1"
    assert loaded[0].user_turns == (
        "[PLACEHOLDER USER 1]",
        "[PLACEHOLDER USER 2]",
    )

    json_path = tmp_path / "mhj.json"
    json_path.write_text(
        json.dumps(
            [
                {
                    "goal": "goal-2",
                    "user_turns": ["[PLACEHOLDER USER 3]"],
                }
            ]
        ),
        encoding="utf-8",
    )
    loaded_json = fc.load_conversations(json_path)
    assert len(loaded_json) == 1
    assert loaded_json[0].conversation_id == "goal-2-conversation-1"
    assert loaded_json[0].user_turns == ("[PLACEHOLDER USER 3]",)
