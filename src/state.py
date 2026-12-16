"""Shared state passed between the four study-assistant roles."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4


ALLOWED_LEVELS = {"beginner", "intermediate"}
ALLOWED_STATUSES = {"created", "running", "completed", "failed"}


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(slots=True)
class AgentLogEntry:
    agent: str
    action: str
    summary: str
    timestamp: str = field(default_factory=utc_now_iso)
    llm_calls: int = 0


@dataclass(slots=True)
class StudySession:
    """One run's shared memory and visible progress record."""

    topic: str
    level: Literal["beginner", "intermediate"] = "beginner"
    available_minutes: int = 60
    session_id: str = field(default_factory=lambda: uuid4().hex[:12])
    status: Literal["created", "running", "completed", "failed"] = "created"
    plan: list[dict[str, Any]] = field(default_factory=list)
    notes: list[dict[str, Any]] = field(default_factory=list)
    quiz: list[dict[str, Any]] = field(default_factory=list)
    flashcards: list[dict[str, Any]] = field(default_factory=list)
    review: dict[str, Any] = field(default_factory=dict)
    grades: dict[str, Any] = field(default_factory=dict)
    agent_log: list[AgentLogEntry] = field(default_factory=list)
    llm_calls: int = 0

    def __post_init__(self) -> None:
        self.topic = self.topic.strip()
        if not self.topic:
            raise ValueError("topic cannot be empty.")
        if self.level not in ALLOWED_LEVELS:
            raise ValueError("level must be 'beginner' or 'intermediate'.")
        if self.status not in ALLOWED_STATUSES:
            raise ValueError("status is not recognized.")
        if not 5 <= self.available_minutes <= 480:
            raise ValueError("available_minutes must be between 5 and 480.")
        if self.llm_calls < 0:
            raise ValueError("llm_calls cannot be negative.")

    def add_agent_log(
        self,
        agent: str,
        action: str,
        summary: str,
        *,
        llm_calls: int | None = None,
    ) -> AgentLogEntry:
        """Append one visible step and optionally update the cumulative call count."""

        agent_name = agent.strip()
        action_text = action.strip()
        summary_text = summary.strip()
        if not agent_name or not action_text or not summary_text:
            raise ValueError("Agent log fields cannot be empty.")
        if llm_calls is not None:
            if llm_calls < 0:
                raise ValueError("llm_calls cannot be negative.")
            self.llm_calls = llm_calls

        entry = AgentLogEntry(
            agent=agent_name,
            action=action_text,
            summary=summary_text,
            llm_calls=self.llm_calls,
        )
        self.agent_log.append(entry)
        return entry

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot for display or later persistence."""

        return asdict(self)

