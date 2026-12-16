from __future__ import annotations

from copy import deepcopy
from typing import Any

from src.config import Settings
from src.llm import LLMClient


PLAN: dict[str, Any] = {
    "steps": [
        {"step": 1, "title": "Core idea", "goal": "Explain the core idea", "minutes": 15},
        {"step": 2, "title": "Mechanism", "goal": "Trace the mechanism", "minutes": 20},
        {"step": 3, "title": "Practice", "goal": "Apply it in an example", "minutes": 15},
    ]
}


def research_payload() -> dict[str, Any]:
    return {
        "notes": [
            {"step": 1, "content": "Core note.", "citations": []},
            {"step": 2, "content": "Mechanism note.", "citations": []},
            {"step": 3, "content": "Practice note.", "citations": []},
        ]
    }


def quiz_payload() -> dict[str, Any]:
    questions: list[dict[str, Any]] = []
    for number in range(1, 6):
        questions.append(
            {
                "id": f"q{number}",
                "type": "mcq",
                "step": min(number, 3),
                "difficulty": "medium",
                "question": f"Question {number}?",
                "options": ["Option A", "Option B", "Option C", "Option D"],
                "correct_index": 0,
                "explanation": f"Explanation {number}.",
            }
        )
    for number in (6, 7):
        questions.append(
            {
                "id": f"q{number}",
                "type": "short_answer",
                "step": min(number - 4, 3),
                "difficulty": "hard",
                "question": f"Short question {number}?",
                "correct_answer": f"Reference answer {number}.",
                "explanation": f"Short explanation {number}.",
            }
        )
    flashcards = [
        {
            "id": f"f{number}",
            "step": min(number, 3),
            "difficulty": "easy",
            "front": f"Front {number}",
            "back": f"Back {number}",
        }
        for number in range(1, 9)
    ]
    return {"questions": questions, "flashcards": flashcards}


def review_payload(failed: dict[str, str] | None = None) -> dict[str, Any]:
    failed = failed or {}
    ids = [f"q{number}" for number in range(1, 8)] + [f"f{number}" for number in range(1, 9)]
    return {
        "results": [
            {
                "item_id": item_id,
                "status": "fail" if item_id in failed else "pass",
                "reason": failed.get(item_id, "Correct, supported, and unambiguous."),
            }
            for item_id in ids
        ]
    }


def replacement_payload(failed_ids: set[str], *, q2_correct_index: int = 1) -> dict[str, Any]:
    original = quiz_payload()
    questions: list[dict[str, Any]] = []
    flashcards: list[dict[str, Any]] = []
    for item in original["questions"]:
        if item["id"] in failed_ids and item["type"] == "mcq":
            replaced = deepcopy(item)
            replaced["question"] = f"Replacement for {item['id']}?"
            if item["id"] == "q2":
                replaced["correct_index"] = q2_correct_index
            questions.append(replaced)
        elif item["id"] in failed_ids:
            replaced = deepcopy(item)
            replaced["question"] = f"Replacement for {item['id']}?"
            questions.append(replaced)
    for item in original["flashcards"]:
        if item["id"] in failed_ids:
            replaced = deepcopy(item)
            replaced["front"] = f"Replacement front for {item['id']}"
            flashcards.append(replaced)
    return {"questions": questions, "flashcards": flashcards}


def fake_client(responses: list[object], *, max_llm_calls: int = 10) -> LLMClient:
    settings = Settings(model="fake-model", fake_mode=True, max_llm_calls=max_llm_calls)
    return LLMClient(settings, fake_responses=responses)  # type: ignore[arg-type]
