from __future__ import annotations

import json

import pytest

from src.state import AgentLogEntry, StudySession


def test_new_session_has_the_shared_workflow_fields() -> None:
    session = StudySession(topic="  Transformers  ", level="intermediate", available_minutes=90)

    assert session.topic == "Transformers"
    assert session.level == "intermediate"
    assert session.available_minutes == 90
    assert session.status == "created"
    assert session.plan == []
    assert session.notes == []
    assert session.quiz == []
    assert session.flashcards == []
    assert session.review == {}
    assert session.agent_log == []
    assert session.llm_calls == 0
    assert len(session.session_id) == 12


def test_add_agent_log_updates_calls_and_serializes() -> None:
    session = StudySession(topic="Operating systems")

    entry = session.add_agent_log(
        "Planner",
        "drafted a plan",
        "Created three learning goals.",
        llm_calls=1,
    )
    saved = session.to_dict()
    restored = json.loads(json.dumps(saved))

    assert isinstance(entry, AgentLogEntry)
    assert entry.timestamp.endswith("+00:00")
    assert session.llm_calls == 1
    assert restored["agent_log"][0]["agent"] == "Planner"
    assert restored["llm_calls"] == 1


@pytest.mark.parametrize("topic", ["", "   "])
def test_empty_topic_is_rejected(topic: str) -> None:
    with pytest.raises(ValueError, match="topic"):
        StudySession(topic=topic)


def test_invalid_level_is_rejected() -> None:
    with pytest.raises(ValueError, match="level"):
        StudySession(topic="Databases", level="expert")  # type: ignore[arg-type]


def test_invalid_time_is_rejected() -> None:
    with pytest.raises(ValueError, match="available_minutes"):
        StudySession(topic="Databases", available_minutes=2)


def test_empty_log_fields_are_rejected() -> None:
    session = StudySession(topic="Databases")

    with pytest.raises(ValueError, match="cannot be empty"):
        session.add_agent_log("Quiz", "", "Created questions.")

