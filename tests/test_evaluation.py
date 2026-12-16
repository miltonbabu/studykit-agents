from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from evaluation import run_evaluation as ev
from src.config import Settings
from src.llm import LLMClient, LLMError


def baseline_payload(correct_index: int = 0) -> dict[str, object]:
    quiz: list[dict[str, object]] = []
    for number in range(1, 6):
        quiz.append(
            {
                "id": f"q{number}",
                "type": "mcq",
                "question": f"Question {number}?",
                "options": ["A", "B", "C", "D"],
                "correct_index": correct_index,
                "explanation": f"Explanation {number}.",
            }
        )
    for number in (6, 7):
        quiz.append(
            {
                "id": f"q{number}",
                "type": "short_answer",
                "question": f"Short question {number}?",
                "correct_answer": f"Answer {number}.",
                "explanation": f"Explanation {number}.",
            }
        )
    return {"notes": "Source-grounded notes.", "quiz": quiz}


def evaluation_quiz() -> list[dict[str, object]]:
    valid = baseline_payload()["quiz"]
    assert isinstance(valid, list)
    return [dict(item) for item in valid]


def write_synthetic_raw(raw_dir: Path, topics: list[dict[str, str]]) -> None:
    for method in ev.METHODS:
        for topic in topics:
            record = {
                "method": method,
                "topic_id": topic["id"],
                "topic": topic["topic"],
                "model": "deepseek-chat",
                "temperature": 0.2,
                "runtime_seconds": 4.0 if method == "multi_agent" else 1.5,
                "status": "completed",
                "usage": {
                    "calls": 6 if method == "multi_agent" else 1,
                    "provider_usage_returned": True,
                    "prompt_tokens": 600 if method == "multi_agent" else 300,
                    "completion_tokens": 200 if method == "multi_agent" else 100,
                    "total_tokens": 800 if method == "multi_agent" else 400,
                },
                "output": {
                    "notes": "Synthetic test notes.",
                    "quiz": evaluation_quiz(),
                },
            }
            path = raw_dir / method / f"{topic['id']}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record), encoding="utf-8")


def read_rubric(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rubric(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ev.RUBRIC_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_baseline_validator_accepts_the_fixed_schema() -> None:
    result = ev.validate_baseline_output(baseline_payload(correct_index=2))

    assert result["notes"] == "Source-grounded notes."
    assert [item["id"] for item in result["quiz"]] == [f"q{n}" for n in range(1, 8)]
    assert result["quiz"][0]["correct_index"] == 2


def test_baseline_validator_rejects_wrong_counts_or_missing_fields() -> None:
    payload = baseline_payload()
    quiz = payload["quiz"]
    assert isinstance(quiz, list)
    quiz.pop()
    with pytest.raises(LLMError, match="q1 through q7"):
        ev.validate_baseline_output(payload)

    payload = baseline_payload()
    quiz = payload["quiz"]
    assert isinstance(quiz, list)
    quiz[0]["options"] = ["Only one"]  # type: ignore[index]
    with pytest.raises(LLMError, match="four"):
        ev.validate_baseline_output(payload)


def test_baseline_run_is_exactly_one_llm_call(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_build(settings: Settings) -> LLMClient:
        fake_settings = Settings(model="fake-model", fake_mode=True)
        return LLMClient(fake_settings, fake_responses=[baseline_payload()])

    monkeypatch.setattr(ev, "build_llm_client", fake_build)
    topic = {"id": "demo", "topic": "Demo", "passage": "A source passage."}

    record = ev.run_one(Settings(model="fake-model", fake_mode=True), "baseline", topic)

    assert record["status"] == "completed"
    assert record["usage"]["calls"] == 1
    assert len(record["output"]["quiz"]) == 7
    assert "not-a-real-key" not in json.dumps(record)


def test_blinded_review_maps_back_to_methods_and_computes_real_counts(tmp_path: Path) -> None:
    topics = ev.load_topics()
    raw_dir = tmp_path / "raw"
    write_synthetic_raw(raw_dir, topics)
    review_sheet = tmp_path / "review_sheet.csv"
    rubric_path = tmp_path / "rubric.csv"
    blind_key = tmp_path / "blind_key.json"

    assert ev.prepare_review(
        raw_dir=raw_dir,
        review_sheet_path=review_sheet,
        rubric_path=rubric_path,
        blind_key_path=blind_key,
    ) == 70

    sheet_text = review_sheet.read_text(encoding="utf-8")
    assert "response_group" in sheet_text
    assert "multi_agent" not in sheet_text and "baseline" not in sheet_text
    with review_sheet.open("r", encoding="utf-8", newline="") as handle:
        assert len({row["response_group"] for row in csv.DictReader(handle)}) == 10

    key_rows = json.loads(blind_key.read_text(encoding="utf-8"))
    rows = read_rubric(rubric_path)
    for row in rows:
        mapping = next(item for item in key_rows if item["review_id"] == row["review_id"])
        flags = [0, 0, 0, 0]
        notes = ""
        if mapping["method"] == "multi_agent" and mapping["item_id"] == "q1":
            flags[0] = 1
            notes = "Synthetic wrong key."
        if mapping["method"] == "baseline" and mapping["item_id"] == "q6":
            flags[2] = 1
            notes = "Synthetic ambiguous item."
        row.update(
            {
                "pass": "no" if any(flags) else "yes",
                "wrong_key": str(flags[0]),
                "unsupported": str(flags[1]),
                "ambiguous": str(flags[2]),
                "duplicate": str(flags[3]),
                "notes": notes,
            }
        )
    write_rubric(rubric_path, rows)

    results = ev.build_results(
        raw_dir=raw_dir,
        blind_key_path=blind_key,
        rubric_path=rubric_path,
    )

    multi = results["methods"]["multi_agent"]
    baseline = results["methods"]["baseline"]
    assert (multi["usable"], multi["total"], multi["wrong_key"]) == (30, 35, 5)
    assert (baseline["usable"], baseline["total"], baseline["ambiguous"]) == (30, 35, 5)
    assert multi["by_type"]["mcq"] == {"usable": 20, "total": 25}
    assert baseline["by_type"]["short_answer"] == {"usable": 5, "total": 10}
    assert multi["mean_runtime_seconds"] == 4.0
    assert baseline["mean_runtime_seconds"] == 1.5
    assert multi["mean_tokens"]["total"] == 800.0
    assert baseline["mean_llm_calls"] == 1.0
    markdown = ev.render_results_markdown(results)
    assert "| Multi-agent (with reviewer loop) | 30 | 35 | 85.7%" in markdown


def test_rubric_rejects_inconsistent_pass_and_flag_values(tmp_path: Path) -> None:
    topics = ev.load_topics()
    raw_dir = tmp_path / "raw"
    write_synthetic_raw(raw_dir, topics)
    review_sheet = tmp_path / "review_sheet.csv"
    rubric_path = tmp_path / "rubric.csv"
    blind_key = tmp_path / "blind_key.json"
    ev.prepare_review(
        raw_dir=raw_dir,
        review_sheet_path=review_sheet,
        rubric_path=rubric_path,
        blind_key_path=blind_key,
    )
    rows = read_rubric(rubric_path)
    rows[0].update(
        {"pass": "yes", "wrong_key": "1", "unsupported": "0", "ambiguous": "0", "duplicate": "0"}
    )
    write_rubric(rubric_path, rows)

    with pytest.raises(ev.EvaluationError, match="exactly when"):
        ev.build_results(raw_dir=raw_dir, blind_key_path=blind_key, rubric_path=rubric_path)
