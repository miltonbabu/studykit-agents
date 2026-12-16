from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.memory import (
    HistoryError,
    load_sessions,
    make_session_record,
    save_session,
    upsert_session,
    weak_area_summary,
    weak_areas_from_session,
)
from src.state import StudySession


def graded_session() -> StudySession:
    session = StudySession(topic="Transformers", level="beginner", available_minutes=60)
    session.session_id = "session-1"
    session.plan = [
        {"step": 1, "title": "Attention", "goal": "Explain attention", "minutes": 20},
        {"step": 2, "title": "Architecture", "goal": "Describe a block", "minutes": 20},
        {"step": 3, "title": "Practice", "goal": "Trace an example", "minutes": 20},
    ]
    session.quiz = [
        {"id": "q1", "step": 1},
        {"id": "q2", "step": 1},
        {"id": "q3", "step": 2},
        {"id": "q4", "step": 3},
    ]
    session.grades = {
        "score": {"correct": 1, "total": 4},
        "results": [
            {"item_id": "q1", "correct": False},
            {"item_id": "q2", "correct": True},
            {"item_id": "q3", "correct": False},
            {"item_id": "q4", "correct": False},
        ],
    }
    return session


def test_weak_areas_group_incorrect_questions_by_plan_step() -> None:
    areas = weak_areas_from_session(graded_session())

    assert areas == [
        {"step": 1, "title": "Attention", "incorrect": 1, "question_ids": ["q1"]},
        {"step": 2, "title": "Architecture", "incorrect": 1, "question_ids": ["q3"]},
        {"step": 3, "title": "Practice", "incorrect": 1, "question_ids": ["q4"]},
    ]


def test_ungraded_session_has_no_weak_areas_or_score() -> None:
    session = StudySession(topic="Databases")
    record = make_session_record(session)

    assert record["score"] is None
    assert record["weak_areas"] == []


def test_memory_survives_reload_and_updates_the_same_session(tmp_path: Path) -> None:
    path = tmp_path / "data" / "memory.json"
    session = graded_session()
    first = make_session_record(session)

    save_session(first, path)
    reloaded = load_sessions(path)
    assert [record["session_id"] for record in reloaded] == ["session-1"]
    assert reloaded[0]["score"] == {"correct": 1, "total": 4}

    session.grades = {"score": {"correct": 4, "total": 4}, "results": []}
    updated = make_session_record(session)
    save_session(updated, path)

    reloaded = load_sessions(path)
    assert len(reloaded) == 1
    assert reloaded[0]["score"] == {"correct": 4, "total": 4}
    assert reloaded[0]["weak_areas"] == []
    assert list(path.parent.iterdir()) == [path]


def test_memory_keeps_only_the_ten_newest_sessions() -> None:
    records: list[dict[str, object]] = []
    for number in range(12):
        record = {"session_id": f"s{number}", "topic": f"Topic {number}"}
        records = upsert_session(records, record)

    assert len(records) == 10
    assert [item["session_id"] for item in records] == [f"s{n}" for n in range(11, 1, -1)]


def test_weak_area_summary_is_short_and_caps_areas() -> None:
    records = [
        {
            "topic": "Recent topic " + "x" * 200,
            "weak_areas": [
                {"step": 1, "title": "One " + "y" * 200, "incorrect": 2},
                {"step": 2, "title": "Two", "incorrect": 1},
            ],
        },
        {"topic": "Older topic", "weak_areas": [{"step": 1, "title": "Old", "incorrect": 1}]},
        {"topic": "Third topic", "weak_areas": [{"step": 1, "title": "Third", "incorrect": 1}]},
        {"topic": "Too old", "weak_areas": [{"step": 1, "title": "Ignored", "incorrect": 9}]},
    ]

    summary = weak_area_summary(records)

    assert summary.startswith("Recent weak areas from graded quizzes:\n")
    assert len(summary.splitlines()) == 4
    assert "Recent topic" in summary
    assert "Older topic" in summary
    assert "Third topic" not in summary
    assert "Too old" not in summary
    assert len(summary.splitlines()[1]) < 160


def test_damaged_or_missing_memory_file_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "memory.json"
    assert load_sessions(path) == []

    path.write_text("{not valid json", encoding="utf-8")
    assert load_sessions(path) == []
    path.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    assert load_sessions(path) == []


def test_write_failure_is_reported_and_temporary_file_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "memory.json"

    def fail_replace(source: object, target: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("src.memory.os.replace", fail_replace)

    with pytest.raises(HistoryError, match="could not be saved"):
        save_session({"session_id": "s1"}, path)

    assert list(tmp_path.iterdir()) == []
