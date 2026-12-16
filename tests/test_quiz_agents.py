from __future__ import annotations

import pytest

from src.agents import (
    AgentOutputError,
    make_quiz,
    research_notes,
    review_items,
    revise_quiz,
)
from tests.helpers import PLAN, fake_client, quiz_payload, replacement_payload, review_payload


def make_notes() -> list[dict[str, object]]:
    client = fake_client([{"notes": [
        {"step": 1, "content": "Core note.", "citations": []},
        {"step": 2, "content": "Mechanism note.", "citations": []},
        {"step": 3, "content": "Practice note.", "citations": []},
    ]}])
    return research_notes(client, topic="Example", level="beginner", plan=PLAN["steps"])


def test_quiz_returns_exact_counts_types_and_stable_order() -> None:
    client = fake_client([quiz_payload()])

    quiz, cards = make_quiz(client, topic="Example", plan=PLAN["steps"], notes=make_notes())

    assert [item["id"] for item in quiz] == [f"q{index}" for index in range(1, 8)]
    assert [item["type"] for item in quiz] == ["mcq"] * 5 + ["short_answer"] * 2
    assert [item["id"] for item in cards] == [f"f{index}" for index in range(1, 9)]
    assert client.call_count == 1


def test_quiz_retries_once_after_an_invalid_structure() -> None:
    incomplete = quiz_payload()
    incomplete["questions"].pop()
    client = fake_client([incomplete, quiz_payload()])

    quiz, cards = make_quiz(client, topic="Example", plan=PLAN["steps"], notes=make_notes())

    assert len(quiz) == 7
    assert len(cards) == 8
    assert client.call_count == 2


def test_quiz_fails_cleanly_after_two_invalid_structures() -> None:
    incomplete = quiz_payload()
    incomplete["questions"].pop()
    client = fake_client([incomplete, incomplete])

    with pytest.raises(AgentOutputError, match="wrong set"):
        make_quiz(client, topic="Example", plan=PLAN["steps"], notes=make_notes())
    assert client.call_count == 2


def test_review_covers_every_question_and_flashcard() -> None:
    quiz, cards = quiz_payload()["questions"], quiz_payload()["flashcards"]
    client = fake_client([review_payload({"q2": "The stated key is wrong."})])

    results = review_items(
        client,
        topic="Example",
        notes=make_notes(),
        quiz=quiz,
        flashcards=cards,
    )

    assert len(results) == 15
    failed = [result for result in results if result["status"] == "fail"]
    assert failed == [{"item_id": "q2", "status": "fail", "reason": "The stated key is wrong."}]
    assert client.call_count == 1


def test_review_retries_when_an_item_is_missing() -> None:
    original = quiz_payload()
    incomplete = review_payload()
    incomplete["results"].pop()
    client = fake_client([incomplete, review_payload()])

    results = review_items(
        client,
        topic="Example",
        notes=make_notes(),
        quiz=original["questions"],
        flashcards=original["flashcards"],
    )

    assert len(results) == 15
    assert client.call_count == 2


def test_revision_returns_only_failed_flashcards_when_questions_all_passed() -> None:
    original = quiz_payload()
    review = review_payload({"f4": "The back does not answer the front."})["results"]
    client = fake_client([replacement_payload({"f4"})])

    questions, cards = revise_quiz(
        client,
        topic="Example",
        plan=PLAN["steps"],
        notes=make_notes(),
        quiz=original["questions"],
        flashcards=original["flashcards"],
        review_results=review,
    )

    assert questions == []
    assert [card["id"] for card in cards] == ["f4"]
    assert cards[0]["front"] == "Replacement front for f4"


def test_revision_does_not_call_the_model_when_nothing_failed() -> None:
    original = quiz_payload()
    client = fake_client([])

    questions, cards = revise_quiz(
        client,
        topic="Example",
        plan=PLAN["steps"],
        notes=make_notes(),
        quiz=original["questions"],
        flashcards=original["flashcards"],
        review_results=review_payload()["results"],
    )

    assert questions == []
    assert cards == []
    assert client.call_count == 0
