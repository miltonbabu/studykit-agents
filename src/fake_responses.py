"""Deterministic scripted provider responses for UI testing and fake mode."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from src.tools import DocumentChunk, search_document


Message = dict[str, str]


_STEP_DEFS = [
    {
        "step": 1,
        "title": "Why database indexes matter",
        "goal": "Explain table scans, selectivity, and the read/write trade-off",
        "minutes": 10,
    },
    {
        "step": 2,
        "title": "B+ tree structure and operations",
        "goal": "Describe internal and leaf nodes, range scans, splits, and merges",
        "minutes": 20,
    },
    {
        "step": 3,
        "title": "Choosing indexes for queries",
        "goal": "Compare clustered, secondary, composite, covering, and hash indexes",
        "minutes": 20,
    },
]

_NOTE_CONTENT = {
    1: (
        "An index is an extra access path that helps the database avoid a full table scan. "
        "It speeds selective reads, but every index uses storage and adds maintenance work on writes. "
        "Selectivity and database statistics help the query planner decide whether the index is worthwhile."
    ),
    2: (
        "A B+ tree keeps all leaves at the same depth. Internal nodes route searches with keys and child pointers; "
        "leaves hold keys plus row locators or clustered rows and are linked in sorted order. "
        "That supports both point lookups and range scans. Overflow causes splits, while deletions can merge or redistribute nodes."
    ),
    3: (
        "Choose indexes from real query patterns. A composite index is ordered by its first column and then later columns, "
        "so leading columns matter. A covering index includes every column a query needs and can avoid table-row fetches. "
        "Clustered and secondary indexes differ in storage order; hash indexes help equality but do not preserve range order."
    ),
}


def _plan_response(messages: Sequence[Message]) -> dict[str, Any]:
    payload = json.loads(messages[-1]["content"])
    available = int(payload.get("available_minutes", 50))
    first = max(1, available // 5)
    second = max(1, available * 2 // 5)
    third = available - first - second
    minutes = [first, second, third]
    return {
        "steps": [
            {
                "title": step["title"],
                "goal": step["goal"],
                "minutes": minutes[index],
            }
            for index, step in enumerate(_STEP_DEFS)
        ]
    }


def _initial_quiz() -> dict[str, Any]:
    questions = [
        {
            "id": "q1",
            "type": "mcq",
            "step": 1,
            "difficulty": "easy",
            "question": "What is a main trade-off of adding a database index?",
            "options": [
                "Faster reads may be offset by slower writes and extra storage",
                "Indexes remove all need for query planning",
                "Indexes make every write cheaper",
                "Indexes eliminate the need to read table pages",
            ],
            "correct_index": 0,
            "explanation": "Indexes speed many lookups, but they consume storage and must be maintained as rows change.",
        },
        {
            "id": "q2",
            "type": "mcq",
            "step": 2,
            "difficulty": "easy",
            "question": "Which nodes of a B+ tree store row identifiers or records?",
            "options": [
                "Internal nodes only",
                "Leaf nodes",
                "Only the root",
                "Only free pages",
            ],
            # Deliberately wrong in the first round; Reviewer rejects it and the replacement fixes it.
            "correct_index": 0,
            "explanation": "Leaf nodes contain index keys with row identifiers or clustered records; internal nodes contain routing keys and child pointers.",
        },
        {
            "id": "q3",
            "type": "mcq",
            "step": 2,
            "difficulty": "easy",
            "question": "Why are B+ tree leaf pages linked in sorted order?",
            "options": [
                "To make every lookup return exactly one row",
                "To remove the need for internal nodes",
                "To let a range scan follow sibling leaves without returning to the root each time",
                "To prevent nodes from splitting",
            ],
            "correct_index": 2,
            "explanation": "Sorted sibling links let a range scan continue from the first matching leaf through later matching leaves.",
        },
        {
            "id": "q4",
            "type": "mcq",
            "step": 2,
            "difficulty": "medium",
            "question": "What happens when an insertion overflows a B+ tree node?",
            "options": [
                "The node splits, and the split may propagate upward",
                "The entire index is rebuilt from the root",
                "All leaf links are deleted",
                "The node becomes a hash bucket",
            ],
            "correct_index": 0,
            "explanation": "An overflowing node splits into two nodes; its parent gains a routing key and may also overflow.",
        },
        {
            "id": "q5",
            "type": "mcq",
            "step": 3,
            "difficulty": "medium",
            "question": "For a composite B+ tree index on (last_name, first_name), which lookup most directly uses its ordered path?",
            "options": [
                "Filtering only on first_name",
                "Sorting only by first_name",
                "Filtering on last_name, optionally then first_name",
                "A lookup that ignores column order",
            ],
            "correct_index": 2,
            "explanation": "The index is ordered first by last_name and then by first_name, so the leading column is the direct entry point.",
        },
        {
            "id": "q6",
            "type": "short_answer",
            "step": 2,
            "difficulty": "medium",
            "question": "After finding the first matching leaf, how can a B+ tree continue a range scan?",
            "correct_answer": "Follow linked sibling leaves in sorted order without returning to the root each time.",
            "explanation": "Leaf pages are linked in key order, so the scan advances through siblings.",
        },
        {
            "id": "q7",
            "type": "short_answer",
            "step": 3,
            "difficulty": "medium",
            "question": "What is a covering index, and why can it reduce reads?",
            "correct_answer": "It contains every column a query needs, so the database can answer from the index without fetching the table row.",
            "explanation": "A covering index supplies all required values, enabling an index-only answer to the query.",
        },
    ]
    flashcards = [
        {"id": "f1", "step": 1, "difficulty": "easy", "front": "Main trade-off of an index?", "back": "Faster reads versus extra storage and slower index maintenance on writes."},
        {"id": "f2", "step": 2, "difficulty": "easy", "front": "What do B+ tree internal nodes contain?", "back": "Routing keys and child pointers, not the table rows."},
        {"id": "f3", "step": 2, "difficulty": "easy", "front": "Why link B+ tree leaves?", "back": "A range scan can follow sorted sibling pages without restarting from the root."},
        {"id": "f4", "step": 2, "difficulty": "medium", "front": "What does an overflowing node do?", "back": "It splits, and the split can propagate upward."},
        {"id": "f5", "step": 2, "difficulty": "easy", "front": "What does balanced mean in a B+ tree?", "back": "Every root-to-leaf path ends at the same depth."},
        {"id": "f6", "step": 3, "difficulty": "medium", "front": "Clustered versus secondary index?", "back": "A clustered index determines row storage order; a secondary index is separate and stores a row locator."},
        {"id": "f7", "step": 3, "difficulty": "medium", "front": "Which column matters most in a composite index?", "back": "The leading column, because entries are ordered by it first."},
        {"id": "f8", "step": 3, "difficulty": "easy", "front": "What is a covering index?", "back": "An index containing every column a query needs, enabling an index-only read."},
    ]
    return {"questions": questions, "flashcards": flashcards}


def build_fake_responses(document_chunks: list[DocumentChunk] | None = None) -> list[Any]:
    """Build one response per successful role call, including one revision and grading."""

    chunks = document_chunks or []
    notes: list[dict[str, Any]] = []
    for step in _STEP_DEFS:
        hits = search_document(f"{step['title']} {step['goal']}", chunks) if chunks else []
        citations = [hits[0]["chunk_id"]] if hits else []
        notes.append(
            {
                "step": step["step"],
                "content": _NOTE_CONTENT[step["step"]],
                "citations": citations,
            }
        )
    research = {"notes": notes}
    quiz = _initial_quiz()

    all_ids = [f"q{number}" for number in range(1, 8)] + [f"f{number}" for number in range(1, 9)]
    first_review = {
        "results": [
            {
                "item_id": item_id,
                "status": "fail" if item_id == "q2" else "pass",
                "reason": (
                    "The answer key points to Option A, but Option B correctly names leaf nodes."
                    if item_id == "q2"
                    else "Correct, supported by the notes, and unambiguous."
                ),
            }
            for item_id in all_ids
        ]
    }
    replacement_q2 = dict(quiz["questions"][1])
    replacement_q2["correct_index"] = 1
    revision = {"questions": [replacement_q2], "flashcards": []}
    second_review = {
        "results": [
            {"item_id": "q2", "status": "pass", "reason": "The answer key now matches the supported answer."}
        ]
    }

    def grade_short_answers(messages: Sequence[Message]) -> dict[str, Any]:
        payload = json.loads(messages[-1]["content"])
        grades = []
        for item in payload["answers_to_grade"]:
            text = item["student_answer"].lower()
            if item["item_id"] == "q6":
                correct = "sibling" in text or "linked" in text or ("follow" in text and "leaf" in text)
                feedback = (
                    "Good: linked sibling leaves let the range scan continue in key order."
                    if correct
                    else "Mention following linked sibling leaves instead of returning to the root."
                )
            else:
                correct = (
                    "every column" in text
                    or "all columns" in text
                    or "all needed" in text
                    or "covering" in text
                )
                feedback = (
                    "Good: a covering index supplies every needed column without a table-row fetch."
                    if correct
                    else "Mention that the index contains every column the query needs."
                )
            grades.append({"item_id": item["item_id"], "correct": correct, "feedback": feedback})
        return {"grades": grades}

    return [_plan_response, research, quiz, first_review, revision, second_review, grade_short_answers]
