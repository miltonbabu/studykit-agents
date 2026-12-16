from __future__ import annotations

import pytest

from src.llm import LLMCallLimitError
from src.semantic_guard import DisabledDuplicateGuard
from src.state import StudySession
from src.workflow import run_study_session
from tests.helpers import PLAN, fake_client, quiz_payload, replacement_payload, research_payload, review_payload


class GuardStub:
    def __init__(self, round_one: list[dict[str, object]], round_two: list[dict[str, object]] | None = None) -> None:
        self.responses = [round_one, round_two or []]
        self.calls = 0

    def check(self, *, quiz, flashcards):
        flagged = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return {
            "status": "completed",
            "model": "test-embedder",
            "similarity_threshold": 0.86,
            "hybrid_threshold": 0.78,
            "checked_count": len(quiz) + len(flashcards),
            "flagged": flagged,
        }


def duplicate_finding(item_id: str = "q2", duplicate_of: str = "q1") -> dict[str, object]:
    return {
        "item_id": item_id,
        "item_type": "question" if item_id.startswith("q") else "flashcard",
        "duplicate_of": duplicate_of,
        "duplicate_of_type": "question" if duplicate_of.startswith("q") else "flashcard",
        "match": "semantic",
        "similarity": 0.93,
        "lexical_jaccard": 0.2,
        "lexical_containment": 0.5,
        "reason": f"Likely semantic duplicate of {duplicate_of}.",
    }


def test_clean_run_needs_one_review_round_and_four_calls() -> None:
    client = fake_client([PLAN, research_payload(), quiz_payload(), review_payload()])
    session = StudySession(topic="Example", available_minutes=60)

    run_study_session(session, client, duplicate_guard=DisabledDuplicateGuard())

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

    run_study_session(session, client, duplicate_guard=DisabledDuplicateGuard())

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

    run_study_session(session, client, duplicate_guard=DisabledDuplicateGuard())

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
        run_study_session(session, client, duplicate_guard=DisabledDuplicateGuard())

    assert session.status == "failed"
    assert session.llm_calls == 5
    assert session.agent_log[-1].agent == "Workflow"
    assert "limit" in session.agent_log[-1].summary


def test_local_duplicate_flag_triggers_the_single_revision_and_rereview_round() -> None:
    second_review = {
        "results": [
            {"item_id": "q2", "status": "pass", "reason": "Replacement is distinct and correct."}
        ]
    }
    client = fake_client(
        [
            PLAN,
            research_payload(),
            quiz_payload(),
            review_payload(),
            replacement_payload({"q2"}),
            second_review,
        ]
    )
    guard = GuardStub([duplicate_finding()])
    session = StudySession(topic="Example", available_minutes=60)

    run_study_session(session, client, duplicate_guard=guard)

    assert session.status == "completed"
    assert session.quiz[1]["question"] == "Replacement for q2?"
    assert session.review["rounds"][0]["failed_ids"] == ["q2"]
    round_one_q2 = next(
        item for item in session.review["rounds"][0]["results"] if item["item_id"] == "q2"
    )
    assert round_one_q2["status"] == "fail"
    assert "duplicate of q1" in round_one_q2["reason"]
    assert session.review["remaining_issues"] == []
    assert guard.calls == 2
    assert session.review["semantic_guard"]["rounds"][0]["flagged"][0]["item_id"] == "q2"
    assert session.review["semantic_guard"]["rounds"][1]["flagged"] == []
    assert session.llm_calls == 6
    assert [entry.agent for entry in session.agent_log] == [
        "Planner",
        "Researcher",
        "Quiz",
        "Semantic guard",
        "Reviewer",
        "Quiz",
        "Semantic guard",
        "Reviewer",
    ]


def test_duplicate_that_survives_one_revision_is_left_as_an_unresolved_issue() -> None:
    second_review = {
        "results": [
            {"item_id": "q2", "status": "pass", "reason": "Looks correct to the LLM reviewer."}
        ]
    }
    client = fake_client(
        [
            PLAN,
            research_payload(),
            quiz_payload(),
            review_payload(),
            replacement_payload({"q2"}),
            second_review,
        ]
    )
    guard = GuardStub([duplicate_finding()], [duplicate_finding()])
    session = StudySession(topic="Example", available_minutes=60)

    run_study_session(session, client, duplicate_guard=guard)

    assert session.review["remaining_issues"] == [
        {
            "item_id": "q2",
            "item_type": "question",
            "reason": "Likely semantic duplicate of q1.",
        }
    ]
    assert session.review["rounds"][1]["failed_ids"] == ["q2"]
    assert session.review["semantic_guard"]["remaining"][0]["item_id"] == "q2"
    assert len(session.review["semantic_guard"]["remaining"]) == 1
    assert guard.calls == 2


def test_replacement_duplicating_a_later_retained_item_is_still_an_unresolved_issue() -> None:
    second_review = {
        "results": [
            {"item_id": "q2", "status": "pass", "reason": "Looks correct to the LLM reviewer."}
        ]
    }
    client = fake_client(
        [
            PLAN,
            research_payload(),
            quiz_payload(),
            review_payload(),
            replacement_payload({"q2"}),
            second_review,
        ]
    )
    # The guard reports the later item (q3) as the duplicate. Here the revised
    # q2 is earlier in the catalog, so the final finding must be attributed to
    # q2 rather than silently discarded because q3 was not revised.
    guard = GuardStub(
        [duplicate_finding()],
        [duplicate_finding(item_id="q3", duplicate_of="q2")],
    )
    session = StudySession(topic="Example", available_minutes=60)

    run_study_session(session, client, duplicate_guard=guard)

    assert session.review["rounds"][1]["failed_ids"] == ["q2"]
    assert session.review["remaining_issues"] == [
        {
            "item_id": "q2",
            "item_type": "question",
            "reason": "Likely semantic duplicate of q3 (embedding similarity 0.93; lexical containment 0.50).",
        }
    ]
    final_finding = session.review["semantic_guard"]["remaining"][0]
    assert final_finding["item_id"] == "q2"
    assert final_finding["duplicate_of"] == "q3"
    assert final_finding["duplicate_of_type"] == "question"


def test_reviewer_and_local_guard_reasons_are_both_preserved_for_the_same_item() -> None:
    first_review = review_payload({"q2": "The stated key is wrong."})
    second_review = {
        "results": [
            {"item_id": "q2", "status": "pass", "reason": "Corrected and supported."}
        ]
    }
    client = fake_client(
        [
            PLAN,
            research_payload(),
            quiz_payload(),
            first_review,
            replacement_payload({"q2"}, q2_correct_index=1),
            second_review,
        ]
    )
    session = StudySession(topic="Example", available_minutes=60)

    run_study_session(session, client, duplicate_guard=GuardStub([duplicate_finding()]))

    failed = next(
        item for item in session.review["rounds"][0]["results"] if item["item_id"] == "q2"
    )
    assert "The stated key is wrong." in failed["reason"]
    assert "Local guard: Likely semantic duplicate of q1." in failed["reason"]
