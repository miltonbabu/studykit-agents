"""Small local JSON memory for completed study sessions."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from src.state import StudySession, utc_now_iso


MAX_SAVED_SESSIONS = 10
MAX_SUMMARY_SESSIONS = 3
MAX_SUMMARY_AREAS = 3


class HistoryError(RuntimeError):
    """Raised when local session history cannot be written."""


def weak_areas_from_session(session: StudySession) -> list[dict[str, Any]]:
    """Group incorrect graded questions by the study-plan step they test."""

    if not session.grades:
        return []

    plan_titles = {
        step["step"]: str(step.get("title", f"Step {step['step']}"))
        for step in session.plan
        if isinstance(step, dict) and isinstance(step.get("step"), int)
    }
    quiz_by_id = {
        item["id"]: item
        for item in session.quiz
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }
    by_step: dict[int, dict[str, Any]] = {}
    for result in session.grades.get("results", []):
        if not isinstance(result, dict) or result.get("correct") is not False:
            continue
        item_id = result.get("item_id")
        question = quiz_by_id.get(item_id) if isinstance(item_id, str) else None
        if question is None:
            continue
        step = question.get("step")
        if isinstance(step, bool) or not isinstance(step, int):
            continue
        area = by_step.setdefault(
            step,
            {
                "step": step,
                "title": plan_titles.get(step, f"Step {step}"),
                "incorrect": 0,
                "question_ids": [],
            },
        )
        area["incorrect"] += 1
        area["question_ids"].append(item_id)
    return list(by_step.values())


def make_session_record(session: StudySession) -> dict[str, Any]:
    """Build the compact history record kept for one completed session."""

    score: dict[str, int] | None = None
    raw_score = session.grades.get("score") if session.grades else None
    if isinstance(raw_score, dict):
        correct, total = raw_score.get("correct"), raw_score.get("total")
        if (
            isinstance(correct, int)
            and not isinstance(correct, bool)
            and isinstance(total, int)
            and not isinstance(total, bool)
        ):
            score = {"correct": correct, "total": total}

    return {
        "session_id": session.session_id,
        "timestamp": utc_now_iso(),
        "topic": session.topic,
        "level": session.level,
        "score": score,
        "weak_areas": weak_areas_from_session(session),
    }


def upsert_session(
    records: list[dict[str, Any]],
    record: dict[str, Any],
    *,
    max_records: int = MAX_SAVED_SESSIONS,
) -> list[dict[str, Any]]:
    """Put the newest session first, update repeats by id, and cap the list."""

    session_id = record.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("A history record needs a session_id.")
    remaining = [
        dict(item)
        for item in records
        if isinstance(item, dict) and item.get("session_id") != session_id
    ]
    return [dict(record), *remaining][:max_records]


def load_sessions(path: Path) -> list[dict[str, Any]]:
    """Read history defensively; a missing or damaged file means no history yet."""

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, UnicodeError, json.JSONDecodeError):
        return []
    if not isinstance(raw, list):
        return []
    records = [
        dict(item)
        for item in raw
        if isinstance(item, dict) and isinstance(item.get("session_id"), str)
    ]
    return records[:MAX_SAVED_SESSIONS]


def _atomic_write(path: Path, payload: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def save_session(
    record: dict[str, Any],
    path: Path,
    *,
    max_records: int = MAX_SAVED_SESSIONS,
) -> list[dict[str, Any]]:
    """Upsert one record and replace the JSON file atomically."""

    records = upsert_session(load_sessions(path), record, max_records=max_records)
    try:
        _atomic_write(path, records)
    except OSError as exc:
        raise HistoryError(
            "Local study history could not be saved. Check that the project folder is writable."
        ) from exc
    return records


def _short_text(value: Any, limit: int) -> str:
    return " ".join(str(value).split())[:limit]


def weak_area_summary(
    records: list[dict[str, Any]],
    *,
    max_sessions: int = MAX_SUMMARY_SESSIONS,
    max_areas: int = MAX_SUMMARY_AREAS,
) -> str:
    """Return a short Planner hint from recent graded sessions only."""

    lines: list[str] = []
    for record in records[:max_sessions]:
        areas = record.get("weak_areas")
        if not isinstance(areas, list):
            continue
        topic = _short_text(record.get("topic", "Previous topic"), 48)
        for area in areas:
            if not isinstance(area, dict):
                continue
            step = area.get("step")
            incorrect = area.get("incorrect")
            if not isinstance(step, int) or isinstance(step, bool):
                continue
            if not isinstance(incorrect, int) or isinstance(incorrect, bool) or incorrect < 1:
                continue
            title = _short_text(area.get("title", f"Step {step}"), 48)
            lines.append(
                f"- {topic} - step {step} ({title}): {incorrect} incorrect quiz item(s)."
            )
            if len(lines) >= max_areas:
                return "Recent weak areas from graded quizzes:\n" + "\n".join(lines)
    if not lines:
        return ""
    return "Recent weak areas from graded quizzes:\n" + "\n".join(lines)
