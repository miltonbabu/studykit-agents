from __future__ import annotations

import pytest

from src.llm import LLMResponseError
from src.tools import grade_answers
from tests.helpers import fake_client, quiz_payload


def test_mcqs_are_graded_deterministically_and_short_answers_in_one_call() -> None:
    quiz = quiz_payload()["questions"]
    client = fake_client([
        {"grades": [{"item_id": "q6", "correct": True, "feedback": "Matches the reference idea."}]}
    ])
    answers = {"q1": 0, "q2": 2, "q3": 9, "q6": "A valid short answer."}

    graded = grade_answers(client, quiz=quiz, answers=answers)
    by_id = {result["item_id"]: result for result in graded["results"]}

    assert by_id["q1"]["correct"] is True
    assert by_id["q2"]["correct"] is False
    assert by_id["q2"]["correct_answer"] == "Option A"
    assert by_id["q3"]["correct"] is False
    assert by_id["q4"]["correct"] is False
    assert by_id["q5"]["feedback"].startswith("No answer selected.")
    assert by_id["q6"]["correct"] is True
    assert by_id["q6"]["feedback"] == "Matches the reference idea."
    assert by_id["q7"]["correct"] is False
    assert "No answer submitted" in by_id["q7"]["feedback"]
    assert graded["score"] == {"correct": 2, "total": 7}
    assert client.call_count == 1


def test_blank_short_answers_need_no_grader_call() -> None:
    quiz = quiz_payload()["questions"]
    client = fake_client([])

    graded = grade_answers(client, quiz=quiz, answers={"q1": 0, "q6": "   "})

    assert graded["score"] == {"correct": 1, "total": 7}
    assert client.call_count == 0


def test_invalid_short_answer_grades_are_retried_once() -> None:
    quiz = quiz_payload()["questions"]
    client = fake_client([
        {"grades": []},
        {"grades": [{"item_id": "q6", "correct": False, "feedback": "Missing the key idea."}]},
    ])

    graded = grade_answers(client, quiz=quiz, answers={"q6": "An incomplete answer."})

    result = next(item for item in graded["results"] if item["item_id"] == "q6")
    assert result["correct"] is False
    assert result["feedback"] == "Missing the key idea."
    assert client.call_count == 2


def test_invalid_short_answer_grades_fail_after_one_retry() -> None:
    quiz = quiz_payload()["questions"]
    client = fake_client([{"grades": []}, {"grades": []}])

    with pytest.raises(LLMResponseError, match="match every submitted answer"):
        grade_answers(client, quiz=quiz, answers={"q6": "An answer."})
    assert client.call_count == 2
