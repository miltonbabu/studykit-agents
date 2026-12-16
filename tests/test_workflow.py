from __future__ import annotations

import pytest

from src.config import Settings
from src.llm import LLMClient, LLMResponseError
from src.state import StudySession
from src.tools import DocumentChunk
from src.workflow import run_plan_and_research


PLAN = {
    "steps": [
        {"title": "Core idea", "goal": "Explain the core idea", "minutes": 15},
        {"title": "Mechanism", "goal": "Trace the mechanism", "minutes": 20},
        {"title": "Practice", "goal": "Apply it in an example", "minutes": 15},
    ]
}


def fake_client(responses: list[object]) -> LLMClient:
    settings = Settings(model="fake-model", fake_mode=True, max_llm_calls=10)
    return LLMClient(settings, fake_responses=responses)  # type: ignore[arg-type]


def generated_notes() -> dict[str, object]:
    return {
        "notes": [
            {"step": 1, "content": "Core note.", "citations": []},
            {"step": 2, "content": "Mechanism note.", "citations": []},
            {"step": 3, "content": "Practice note.", "citations": []},
        ]
    }


def test_no_document_run_updates_state_and_logs_both_roles() -> None:
    session = StudySession(topic="Study skills", available_minutes=60)
    client = fake_client([PLAN, generated_notes()])

    result = run_plan_and_research(session, client)

    assert result is session
    assert session.status == "completed"
    assert len(session.plan) == 3
    assert len(session.notes) == 3
    assert all(note["generated"] for note in session.notes)
    assert [entry.agent for entry in session.agent_log] == ["Planner", "Researcher"]
    assert session.llm_calls == 2
    assert client.call_count == 2


def test_document_run_keeps_real_citations_and_exposes_unsupported_steps() -> None:
    session = StudySession(topic="Gradient descent", available_minutes=60)
    chunks = [
        DocumentChunk(
            "chunk-0001",
            "ml.md",
            None,
            "Gradient descent updates model parameters using gradients of a loss function.",
        )
    ]
    plan = {
        "steps": [
            {"title": "Gradient descent", "goal": "Explain parameter updates", "minutes": 15},
            {"title": "Learning rate", "goal": "Choose a step size", "minutes": 20},
            {"title": "Practice", "goal": "Solve one update by hand", "minutes": 15},
        ]
    }
    research = {
        "notes": [
            {
                "step": 1,
                "content": "The gradient guides the parameter update.",
                "citations": ["chunk-0001"],
            },
            {"step": 2, "content": "No source detail.", "citations": []},
            {"step": 3, "content": "No source detail.", "citations": []},
        ]
    }
    client = fake_client([plan, research])

    run_plan_and_research(session, client, document_chunks=chunks)

    assert session.notes[0]["citations"] == ["chunk-0001"]
    assert session.notes[0]["evidence_found"] is True
    assert session.notes[1]["evidence_found"] is False
    assert "does not contain" in session.notes[1]["content"]
    assert session.agent_log[-1].action == "wrote document-grounded notes"


def test_llm_failure_marks_session_failed_and_keeps_a_readable_log() -> None:
    session = StudySession(topic="Databases", available_minutes=60)
    client = fake_client(["not json", "still not json"])

    with pytest.raises(LLMResponseError):
        run_plan_and_research(session, client)

    assert session.status == "failed"
    assert session.llm_calls == 2
    assert session.agent_log[-1].agent == "Workflow"
    assert "not valid JSON" in session.agent_log[-1].summary
