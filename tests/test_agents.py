from __future__ import annotations

import json

from src.agents import MISSING_EVIDENCE_TEXT, MODEL_GENERATED_LABEL, _validate_research, plan_study, research_notes
from src.config import Settings
from src.llm import LLMClient
from src.tools import DocumentChunk


def fake_client(responses: list[object]) -> LLMClient:
    settings = Settings(model="fake-model", fake_mode=True, max_llm_calls=10)
    return LLMClient(settings, fake_responses=responses)  # type: ignore[arg-type]


def valid_plan() -> dict[str, object]:
    return {
        "steps": [
            {"title": "Basics", "goal": "Explain the basic idea", "minutes": 10},
            {"title": "Mechanism", "goal": "Trace the main mechanism", "minutes": 20},
            {"title": "Practice", "goal": "Solve one example", "minutes": 15},
        ]
    }


def gradient_chunk() -> DocumentChunk:
    return DocumentChunk(
        chunk_id="chunk-0001",
        source="ml.md",
        page=2,
        text="Gradient descent updates model parameters using gradients of a loss function.",
    )


def test_planner_returns_three_to_six_canonical_steps() -> None:
    client = fake_client([valid_plan()])

    plan = plan_study(
        client,
        topic="Gradient descent",
        level="beginner",
        available_minutes=60,
        weak_areas="Review derivatives",
    )

    assert [step["step"] for step in plan] == [1, 2, 3]
    assert plan[0]["title"] == "Basics"
    assert sum(step["minutes"] for step in plan) == 45
    assert client.call_count == 1



def test_planner_receives_weak_area_summary_in_its_user_prompt() -> None:
    captured: dict[str, object] = {}

    def respond(messages):
        captured["messages"] = messages
        return valid_plan()

    client = fake_client([respond])
    plan_study(
        client,
        topic="Transformers",
        level="beginner",
        available_minutes=60,
        weak_areas="Recent weak areas:\n- Attention: 2 incorrect quiz item(s).",
    )

    messages = captured["messages"]
    assert isinstance(messages, list)
    payload = json.loads(messages[1]["content"])
    assert payload["weak_areas_from_previous_sessions"] == (
        "Recent weak areas:\n- Attention: 2 incorrect quiz item(s)."
    )

def test_planner_retries_once_when_structure_is_invalid() -> None:
    invalid = {"steps": [{"title": "Only one", "goal": "Too few steps", "minutes": 10}]}
    client = fake_client([invalid, valid_plan()])

    plan = plan_study(client, topic="Databases", level="beginner", available_minutes=45)

    assert len(plan) == 3
    assert client.call_count == 2


def test_planner_rejects_a_plan_that_exceeds_available_time() -> None:
    too_long = {
        "steps": [
            {"title": "A", "goal": "Goal A", "minutes": 30},
            {"title": "B", "goal": "Goal B", "minutes": 30},
            {"title": "C", "goal": "Goal C", "minutes": 30},
        ]
    }
    client = fake_client([too_long, too_long])

    try:
        plan_study(client, topic="Databases", level="beginner", available_minutes=60)
    except Exception as exc:
        assert "exceeds" in str(exc)
    else:
        raise AssertionError("Planner should reject an over-time plan")
    assert client.call_count == 2


def test_researcher_attaches_only_cited_source_metadata() -> None:
    plan = [{"step": 1, "title": "Gradient descent", "goal": "Explain parameter updates", "minutes": 10}]
    raw = {
        "notes": [
            {
                "step": 1,
                "content": "Gradient descent uses loss gradients to update parameters.",
                "citations": ["chunk-0001"],
            }
        ]
    }
    client = fake_client([raw])

    notes = research_notes(
        client,
        topic="Gradient descent",
        level="beginner",
        plan=plan,
        document_chunks=[gradient_chunk()],
    )

    assert notes[0]["evidence_found"] is True
    assert notes[0]["generated"] is False
    assert notes[0]["label"] is None
    assert notes[0]["citations"] == ["chunk-0001"]
    assert notes[0]["sources"] == [{"chunk_id": "chunk-0001", "source": "ml.md", "page": 2}]


def test_researcher_rejects_an_unprovided_citation_then_retries() -> None:
    plan = [{"step": 1, "title": "Gradient descent", "goal": "Explain parameter updates", "minutes": 10}]
    bad = {"notes": [{"step": 1, "content": "Claim.", "citations": ["chunk-9999"]}]}
    good = {"notes": [{"step": 1, "content": "Supported note.", "citations": ["chunk-0001"]}]}
    client = fake_client([bad, good])

    notes = research_notes(
        client,
        topic="Gradient descent",
        level="beginner",
        plan=plan,
        document_chunks=[gradient_chunk()],
    )

    assert notes[0]["citations"] == ["chunk-0001"]
    assert client.call_count == 2



def test_researcher_empty_citations_for_retrieved_candidates_become_an_honest_gap() -> None:
    plan = [{"step": 1, "title": "Gradient descent", "goal": "Explain parameter updates", "minutes": 10}]
    raw = {"notes": [{"step": 1, "content": "Invented detail.", "citations": []}]}
    client = fake_client([raw])

    notes = research_notes(
        client,
        topic="Gradient descent",
        level="beginner",
        plan=plan,
        document_chunks=[gradient_chunk()],
    )

    assert notes[0]["content"] == MISSING_EVIDENCE_TEXT
    assert notes[0]["evidence_found"] is False
    assert notes[0]["citations"] == []
    assert notes[0]["sources"] == []
    assert client.call_count == 1

def test_notes_without_a_document_are_always_labelled_model_generated() -> None:
    plan = [{"step": 1, "title": "Basics", "goal": "Explain the idea", "minutes": 10}]
    raw = {"notes": [{"step": 1, "content": "A short generated note.", "citations": []}]}
    client = fake_client([raw])

    notes = research_notes(client, topic="Anything", level="beginner", plan=plan)

    assert notes[0]["generated"] is True
    assert notes[0]["label"] == MODEL_GENERATED_LABEL
    assert notes[0]["citations"] == []
    assert notes[0]["sources"] == []


def test_a_step_with_no_retrieved_evidence_gets_an_honest_gap_note() -> None:
    plan = [{"step": 1, "title": "Photosynthesis", "goal": "Explain chlorophyll and the Calvin cycle", "minutes": 10}]
    raw = {"notes": [{"step": 1, "content": "Invented detail.", "citations": []}]}
    client = fake_client([raw])

    notes = research_notes(
        client,
        topic="Biology",
        level="beginner",
        plan=plan,
        document_chunks=[gradient_chunk()],
    )

    assert notes[0]["content"] == MISSING_EVIDENCE_TEXT
    assert notes[0]["evidence_found"] is False
    assert notes[0]["citations"] == []

def test_researcher_can_cite_a_supplied_excerpt_retrieved_for_another_step() -> None:
    plan = [
        {"step": 1, "title": "Basics", "goal": "Explain the basics", "minutes": 10},
        {"step": 2, "title": "Mechanism", "goal": "Explain the mechanism", "minutes": 10},
    ]
    evidence = {
        1: [{"chunk_id": "chunk-0001", "source": "db.md", "page": 1, "text": "Index basics."}],
        2: [{"chunk_id": "chunk-0002", "source": "db.md", "page": 2, "text": "B+ tree mechanics."}],
    }
    raw = {
        "notes": [
            {"step": 1, "content": "Uses the supplied mechanics excerpt.", "citations": ["chunk-0002"]},
            {"step": 2, "content": "Uses the mechanics excerpt.", "citations": ["chunk-0002"]},
        ]
    }

    notes = _validate_research(raw, plan=plan, evidence_by_step=evidence, has_document=True)

    assert notes[0]["evidence_found"] is True
    assert notes[0]["citations"] == ["chunk-0002"]
    assert notes[0]["sources"] == [{"chunk_id": "chunk-0002", "source": "db.md", "page": 2}]
