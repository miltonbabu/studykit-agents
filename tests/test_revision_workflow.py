from __future__ import annotations

import pytest

from src.llm import LLMCallLimitError
from src.state import StudySession
from src.workflow import run_study_session
from tests.helpers import PLAN, fake_client, quiz_payload, replacement_payload, research_payload, review_payload


def test_clean_run_needs_one_review_round_and_four_calls() -> None:
    client = fake_client([PLAN, research_payload(), quiz_payload(), review_payload()])
    session = StudySession(topic="Example", available_minutes=60)

    run_study_session(session, client)

    assert session.status == "completed"
    assert len(session.quiz) == 7
    assert len(session.flashcards) == 8
    assert len(session.review["rounds"]) == 1
    assert session.review["remaining_issues"] == []
    assert [entry.agent for entry in session.agent_log] == ["Planner", "Researcher", "Quiz", "Reviewer"]
    assert session.llm_calls == 4


def test_reviewer_catches_wrong_item_and_accepts_one_replacement() -> None:
    wrong_quiz = quiz_payload()
    wrong_quiz["questions"][1]["correct_index"] = 0
    first_review = review_payload({"q2": "The stated key is wrong; Option B is correct."})
    second_review = {"results": [{"item_id": "q2", "status": "pass", "reason": "Corrected and supported."}]}
    client = fake_client([
        PLAN,
        research_payload(),
        wrong_quiz,
        first_review,
        replacement_payload({"q2"}, q2_correct_index=1),
        second_review,
    ])
    session = StudySession(topic="Example", available_minutes=60)

    run_study_session(session, client)

    assert session.quiz[1]["correct_index"] == 1
    assert session.quiz[1]["question"] == "Replacement for q2?"
    assert len(session.review["rounds"]) == 2
    assert session.review["rounds"][0]["failed_ids"] == ["q2"]
    assert session.review["rounds"][1]["failed_ids"] == []
    assert session.review["remaining_issues"] == []
    assert session.llm_calls == 6
    assert [entry.agent for entry in session.agent_log] == [
        "Planner", "Researcher", "Quiz", "Reviewer", "Quiz", "Reviewer"
    ]


def test_a_replacement_that_still_fails_is_recorded_and_loop_stops() -> None:
    wrong_quiz = quiz_payload()
    call_order: list[str] = []
    original_complete = None
    first_review = review_payload({"q2": "The stated key is wrong."})
    second_review = {"results": [{"item_id": "q2", "status": "fail", "reason": "Still wrong."}]}
    client = fake_client([
        PLAN,
        research_payload(),
        wrong_quiz,
        first_review,
        replacement_payload({"q2"}, q2_correct_index=0),
        second_review,
    ])
    session = StudySession(topic="Example", available_minutes=60)

    run_study_session(session, client)

    assert session.status == "completed"
    assert len(session.review["rounds"]) == 2
    assert session.review["remaining_issues"] == [
        {"item_id": "q2", "item_type": "question", "reason": "Still wrong."}
    ]
    assert sum(entry.agent == "Quiz" for entry in session.agent_log) == 2
    assert sum(entry.agent == "Reviewer" for entry in session.agent_log) == 2
    assert session.llm_calls == 6


def test_call_budget_stops_before_a_second_re_review_when_exhausted() -> None:
    wrong_quiz = quiz_payload()
    first_review = review_payload({"q2": "The stated key is wrong."})
    client = fake_client(
        [
            PLAN,
            research_payload(),
            wrong_quiz,
            first_review,
            replacement_payload({"q2"}),
        ],
        max_llm_calls=5,
    )
    session = StudySession(topic="Example", available_minutes=60)

    with pytest.raises(LLMCallLimitError, match="5-call limit"):
        run_study_session(session, client)

    assert session.status == "failed"
    assert session.llm_calls == 5
    assert session.agent_log[-1].agent == "Workflow"
    assert "limit" in session.agent_log[-1].summary
