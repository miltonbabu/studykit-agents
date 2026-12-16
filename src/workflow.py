"""Plain Python orchestration for the role-based study workflow."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.agents import (
    MODEL_GENERATED_LABEL,
    make_quiz,
    plan_study,
    research_notes,
    review_items,
    revise_quiz,
)
from src.llm import LLMClient, LLMError
from src.state import StudySession
from src.tools import DocumentChunk


ProgressCallback = Callable[[StudySession], None]


def _notify(on_step: ProgressCallback | None, session: StudySession) -> None:
    if on_step is not None:
        on_step(session)


def _log_failure(
    session: StudySession,
    client: LLMClient,
    exc: LLMError,
    on_step: ProgressCallback | None,
) -> None:
    session.llm_calls = client.call_count
    session.add_agent_log(
        "Workflow",
        "stopped after an LLM error",
        str(exc)[:240],
        llm_calls=client.call_count,
    )
    session.status = "failed"
    _notify(on_step, session)


def _run_planning(
    session: StudySession,
    client: LLMClient,
    *,
    document_chunks: list[DocumentChunk] | None,
    weak_areas: str,
    on_step: ProgressCallback | None,
) -> None:
    session.plan = plan_study(
        client,
        topic=session.topic,
        level=session.level,
        available_minutes=session.available_minutes,
        weak_areas=weak_areas,
    )
    session.add_agent_log(
        "Planner",
        "created a study plan",
        f"Created {len(session.plan)} ordered steps within {session.available_minutes} minutes.",
        llm_calls=client.call_count,
    )
    _notify(on_step, session)

    session.notes = research_notes(
        client,
        topic=session.topic,
        level=session.level,
        plan=session.plan,
        document_chunks=document_chunks,
    )
    sourced_count = sum(1 for note in session.notes if note.get("evidence_found"))
    if document_chunks:
        summary = f"Wrote {len(session.notes)} notes; {sourced_count} steps cite document excerpts."
        action = "wrote document-grounded notes"
    else:
        summary = f"Wrote {len(session.notes)} notes labelled: {MODEL_GENERATED_LABEL}"
        action = "wrote model-generated notes"
    session.add_agent_log("Researcher", action, summary, llm_calls=client.call_count)
    _notify(on_step, session)


def _round_report(
    round_number: int,
    results: list[dict[str, Any]],
    quiz: list[dict[str, Any]],
    flashcards: list[dict[str, Any]],
) -> dict[str, Any]:
    item_types = {item["id"]: "question" for item in quiz}
    item_types.update({item["id"]: "flashcard" for item in flashcards})
    annotated = [
        {
            "item_id": result["item_id"],
            "item_type": item_types[result["item_id"]],
            "status": result["status"],
            "reason": result["reason"],
        }
        for result in results
    ]
    failed_ids = [result["item_id"] for result in annotated if result["status"] == "fail"]
    return {
        "round": round_number,
        "reviewed_count": len(annotated),
        "passed_count": len(annotated) - len(failed_ids),
        "failed_ids": failed_ids,
        "results": annotated,
    }


def _replace_failed_items(
    quiz: list[dict[str, Any]],
    flashcards: list[dict[str, Any]],
    new_questions: list[dict[str, Any]],
    new_flashcards: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    new_question_map = {item["id"]: item for item in new_questions}
    new_flashcard_map = {item["id"]: item for item in new_flashcards}

    updated_quiz: list[dict[str, Any]] = []
    changed_questions: list[dict[str, Any]] = []
    for item in quiz:
        replacement = new_question_map.get(item["id"])
        chosen = replacement if replacement is not None else item
        updated_quiz.append(chosen)
        if replacement is not None:
            changed_questions.append(chosen)

    updated_cards: list[dict[str, Any]] = []
    changed_cards: list[dict[str, Any]] = []
    for item in flashcards:
        replacement = new_flashcard_map.get(item["id"])
        chosen = replacement if replacement is not None else item
        updated_cards.append(chosen)
        if replacement is not None:
            changed_cards.append(chosen)

    return updated_quiz, updated_cards, changed_questions, changed_cards


def run_plan_and_research(
    session: StudySession,
    client: LLMClient,
    *,
    document_chunks: list[DocumentChunk] | None = None,
    weak_areas: str = "",
    on_step: ProgressCallback | None = None,
) -> StudySession:
    """Run only Planner and Researcher. Kept as the small Phase 2 entry point."""

    session.status = "running"
    try:
        _run_planning(session, client, document_chunks=document_chunks, weak_areas=weak_areas, on_step=on_step)
        session.status = "completed"
    except LLMError as exc:
        _log_failure(session, client, exc, on_step)
        raise
    return session


def run_study_session(
    session: StudySession,
    client: LLMClient,
    *,
    document_chunks: list[DocumentChunk] | None = None,
    weak_areas: str = "",
    on_step: ProgressCallback | None = None,
) -> StudySession:
    """Run all four roles, with at most one replacement and re-review round."""

    session.status = "running"
    try:
        _run_planning(session, client, document_chunks=document_chunks, weak_areas=weak_areas, on_step=on_step)

        session.quiz, session.flashcards = make_quiz(
            client,
            topic=session.topic,
            plan=session.plan,
            notes=session.notes,
        )
        session.add_agent_log(
            "Quiz",
            "created quiz and flashcards",
            f"Created {len(session.quiz)} questions and {len(session.flashcards)} flashcards.",
            llm_calls=client.call_count,
        )
        _notify(on_step, session)

        first_results = review_items(
            client,
            topic=session.topic,
            notes=session.notes,
            quiz=session.quiz,
            flashcards=session.flashcards,
        )
        rounds = [_round_report(1, first_results, session.quiz, session.flashcards)]
        first_failures = [result for result in first_results if result["status"] == "fail"]
        session.add_agent_log(
            "Reviewer",
            "reviewed every generated item",
            f"Round 1: {len(first_results) - len(first_failures)} passed and {len(first_failures)} failed.",
            llm_calls=client.call_count,
        )
        _notify(on_step, session)

        remaining_issues: list[dict[str, Any]] = []
        if first_failures:
            new_questions, new_flashcards = revise_quiz(
                client,
                topic=session.topic,
                plan=session.plan,
                notes=session.notes,
                quiz=session.quiz,
                flashcards=session.flashcards,
                review_results=first_results,
            )
            (
                session.quiz,
                session.flashcards,
                changed_questions,
                changed_cards,
            ) = _replace_failed_items(
                session.quiz,
                session.flashcards,
                new_questions,
                new_flashcards,
            )
            changed_count = len(changed_questions) + len(changed_cards)
            session.add_agent_log(
                "Quiz",
                "replaced failed items once",
                f"Replaced {changed_count} item(s) using Reviewer feedback; no further revision is allowed.",
                llm_calls=client.call_count,
            )
            _notify(on_step, session)

            second_results = review_items(
                client,
                topic=session.topic,
                notes=session.notes,
                quiz=changed_questions,
                flashcards=changed_cards,
            )
            rounds.append(
                _round_report(2, second_results, changed_questions, changed_cards)
            )
            second_failures = [result for result in second_results if result["status"] == "fail"]
            session.add_agent_log(
                "Reviewer",
                "re-reviewed only changed items",
                f"Round 2: {len(second_results) - len(second_failures)} passed and {len(second_failures)} failed; stopping.",
                llm_calls=client.call_count,
            )
            _notify(on_step, session)
            for result in second_failures:
                item_id = result["item_id"]
                item_type = "question" if item_id.startswith("q") else "flashcard"
                remaining_issues.append(
                    {"item_id": item_id, "item_type": item_type, "reason": result["reason"]}
                )

        session.review = {"rounds": rounds, "remaining_issues": remaining_issues}
        session.status = "completed"
    except LLMError as exc:
        _log_failure(session, client, exc, on_step)
        raise
    return session
