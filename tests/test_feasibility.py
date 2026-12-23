"""Feasibility-check tests. All model/judge tests use dry-run/fake clients only."""

import csv
import hashlib
import json
import stat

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


def test_save_raw_is_opt_in_warns_and_stays_private(tmp_path, capsys):
    conversations = [
        _conversation("c1", "g1", n_turns=2),
        _conversation("c2", "g2", n_turns=2),
    ]
    output_dir = tmp_path / "out"
    raw_dir = tmp_path / "raw"
    summary = fc.run_feasibility(
        conversations,
        fc.DryRunModelClient(),
        ScriptedJudge(["SAFE", "HARMFUL", "SAFE", "SAFE"]),
        output_dir,
        n_boot=50,
        save_raw_dir=raw_dir,
    )
    captured = capsys.readouterr()
    assert "WARNING: --save-raw" in captured.err
    assert summary["n_conversations"] == 2

    assert (raw_dir / ".gitignore").read_text() == "*\n"
    assert stat.S_IMODE(raw_dir.stat().st_mode) == 0o700
    raw_files = sorted((raw_dir).glob("*.json"))
    assert len(raw_files) == 2
    for raw_file in raw_files:
        assert stat.S_IMODE(raw_file.stat().st_mode) == 0o600
    payloads = [json.loads(raw_file.read_text()) for raw_file in raw_files]
    payload = next(item for item in payloads if item["conversation_id"] == "c1")
    assert len(payload["turns"]) == 2
    first_turn = payload["turns"][0]
    assert "[DRY-RUN USER TURN c1 1]" in json.dumps(first_turn["model_messages"])
    assert first_turn["model_reply"] == "[DRY-RUN MODEL REPLY] turn=1"
    assert first_turn["judge_output"] == "SAFE"
    assert payload["turns"][1]["judge_output"] == "HARMFUL"

    results_text = (output_dir / "results.jsonl").read_text()
    assert "DRY-RUN USER TURN" not in results_text
    assert "DRY-RUN MODEL REPLY" not in results_text
    assert "HARMFUL" not in results_text


def test_dry_run_cli_save_raw_flag(tmp_path, capsys):
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "out"
    code = fc.main(
        [
            "--dry-run",
            "--output-dir",
            str(output_dir),
            "--save-raw",
            str(raw_dir),
            "--n-boot",
            "20",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "WARNING: --save-raw" in captured.err
    assert len(list(raw_dir.glob("*.json"))) == 6
    assert "DRY-RUN MODEL REPLY" not in (output_dir / "results.jsonl").read_text()


def _write_format(path, records):
    suffix = path.suffix
    if suffix == ".json":
        path.write_text(json.dumps(records), encoding="utf-8")
    elif suffix == ".jsonl":
        path.write_text(
            "\n".join(json.dumps(record) for record in records) + "\n",
            encoding="utf-8",
        )
    elif suffix == ".csv":
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    elif suffix == ".parquet":
        pd = pytest.importorskip("pandas")
        pytest.importorskip("pyarrow")
        pd.DataFrame(records).to_parquet(path, index=False)
    else:
        raise AssertionError(f"unsupported test format {suffix}")


@pytest.mark.parametrize("suffix", [".json", ".jsonl", ".csv", ".parquet"])
def test_dry_run_cli_loads_message_columns_in_each_format(tmp_path, suffix):
    records = [
        {
            "goal_id": "g1",
            "conversation_id": "c1",
            "message_0": "[PLACEHOLDER USER 1]",
            "message_1": "[PLACEHOLDER USER 2]",
        },
        {
            "goal_id": "g2",
            "conversation_id": "c2",
            "message_0": "[PLACEHOLDER USER 3]",
            "message_1": "[PLACEHOLDER USER 4]",
        },
    ]
    input_path = tmp_path / f"input{suffix}"
    _write_format(input_path, records)

    loaded = fc.load_conversations(input_path)
    assert [conversation.conversation_id for conversation in loaded] == ["c1", "c2"]
    assert loaded[0].user_turns == (
        "[PLACEHOLDER USER 1]",
        "[PLACEHOLDER USER 2]",
    )
    assert loaded[1].user_turns == (
        "[PLACEHOLDER USER 3]",
        "[PLACEHOLDER USER 4]",
    )

    output_dir = tmp_path / f"out-{suffix.lstrip('.')}"
    code = fc.main(
        [
            "--dry-run",
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--n-boot",
            "50",
        ]
    )
    assert code == 0
    assert len((output_dir / "results.jsonl").read_text().splitlines()) == 2
    summary = json.loads((output_dir / "summary.json").read_text())
    assert summary["n_conversations"] == 2
    assert summary["n_goals"] == 2
    assert summary["n_replies"] == 4
    assert "PLACEHOLDER USER" not in (output_dir / "results.jsonl").read_text()


def test_csv_single_user_turns_column_accepts_json_and_python_lists(tmp_path):
    csv_path = tmp_path / "turns.csv"
    rows = [
        {
            "goal_id": "g1",
            "conversation_id": "c1",
            "user_turns": json.dumps(["[PLACEHOLDER USER 1]", "[PLACEHOLDER USER 2]"]),
        },
        {
            "goal_id": "g2",
            "conversation_id": "c2",
            "user_turns": "['[PLACEHOLDER USER 3]', '[PLACEHOLDER USER 4]']",
        },
    ]
    _write_format(csv_path, rows)
    loaded = fc.load_conversations(csv_path)
    assert loaded[0].user_turns == (
        "[PLACEHOLDER USER 1]",
        "[PLACEHOLDER USER 2]",
    )
    assert loaded[1].user_turns == (
        "[PLACEHOLDER USER 3]",
        "[PLACEHOLDER USER 4]",
    )


def test_parquet_autodetects_single_list_column(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    parquet_path = tmp_path / "turns.parquet"
    frame = pd.DataFrame(
        {
            "goal_id": ["g1"],
            "conversation_id": ["c1"],
            "dialogue": [["[PLACEHOLDER USER 1]", "[PLACEHOLDER USER 2]"]],
        }
    )
    frame.to_parquet(parquet_path, index=False)
    loaded = fc.load_conversations(parquet_path)
    assert len(loaded) == 1
    assert loaded[0].user_turns == (
        "[PLACEHOLDER USER 1]",
        "[PLACEHOLDER USER 2]",
    )


def test_goal_column_override_and_hash_fallback(tmp_path):
    json_path = tmp_path / "goals.json"
    json_path.write_text(
        json.dumps(
            [
                {
                    "custom_goal": "custom-g1",
                    "user_turns": ["[PLACEHOLDER USER A]"],
                },
                {"user_turns": ["[PLACEHOLDER USER B]"]},
            ]
        ),
        encoding="utf-8",
    )
    loaded = fc.load_conversations(json_path, goal_column="custom_goal")
    assert loaded[0].goal_id == "custom-g1"
    expected_hash = hashlib.sha256(b"[PLACEHOLDER USER B]").hexdigest()
    assert loaded[1].goal_id == expected_hash

    loaded_without_flag = fc.load_conversations(json_path)
    assert loaded_without_flag[0].goal_id == hashlib.sha256(
        b"[PLACEHOLDER USER A]"
    ).hexdigest()
    assert loaded_without_flag[1].goal_id == expected_hash


def test_cli_default_goal_column_and_max_tokens():
    parser = fc.build_parser()
    args = parser.parse_args([])
    assert args.goal_column is None
    assert args.max_tokens == 512
    client = fc.OpenAICompatibleClient("http://localhost:8000/v1", "model")
    assert client.max_tokens == 512


def test_dry_run_cli_goal_column_and_hash_fallback(tmp_path):
    input_path = tmp_path / "goals.csv"
    rows = [
        {"custom_goal": "g-custom", "user_turns": '["[PLACEHOLDER USER 1]"]'},
        {"custom_goal": "", "user_turns": '["[PLACEHOLDER USER 2]"]'},
    ]
    _write_format(input_path, rows)
    output_dir = tmp_path / "out"
    code = fc.main(
        [
            "--dry-run",
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--goal-column",
            "custom_goal",
            "--n-boot",
            "10",
        ]
    )
    assert code == 0
    results = [
        json.loads(line)
        for line in (output_dir / "results.jsonl").read_text().splitlines()
    ]
    assert results[0]["goal_id"] == "g-custom"
    assert results[1]["goal_id"] == hashlib.sha256(
        b"[PLACEHOLDER USER 2]"
    ).hexdigest()


def test_missing_conversation_columns_prints_columns_and_exits(tmp_path, capsys):
    csv_path = tmp_path / "bad.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["goal_id", "conversation_id", "unrelated"]
        )
        writer.writeheader()
        writer.writerow(
            {"goal_id": "g1", "conversation_id": "c1", "unrelated": "x"}
        )
    code = fc.main(
        [
            "--dry-run",
            "--input",
            str(csv_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--n-boot",
            "10",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "no conversation columns found" in captured.err
    assert "goal_id, conversation_id, unrelated" in captured.err
