"""Run the Phase 1 deterministic mock session."""

from __future__ import annotations

import json

from src.config import Settings
from src.llm import build_llm_client
from src.state import StudySession


def main() -> None:
    settings = Settings(model="fake-model", fake_mode=True)
    client = build_llm_client(settings)
    mock_result = client.complete_json(
        [
            {
                "role": "system",
                "content": "Return a small JSON object for a mock study assistant.",
            },
            {"role": "user", "content": "Return a mock study-session summary."},
        ]
    )

    session = StudySession(topic="Database indexing: B+ trees and query performance")
    session.status = "completed"
    session.plan = [
        {"step": 1, "goal": "Explain why indexes trade read speed for write and storage cost", "minutes": 15},
        {"step": 2, "goal": "Describe B+ tree lookups, range scans, and node splits", "minutes": 25},
    ]
    session.add_agent_log(
        "mock",
        "created a deterministic session",
        "Phase 1 state and fake-client smoke test completed.",
        llm_calls=client.call_count,
    )

    # Keep both outputs visible: the fake client parsed JSON and the state is serializable.
    print(json.dumps({"mock_response": mock_result, "session": session.to_dict()}, indent=2))


if __name__ == "__main__":
    main()

