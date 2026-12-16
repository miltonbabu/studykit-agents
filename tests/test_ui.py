from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import app
from src.config import Settings
from src.semantic_guard import DisabledDuplicateGuard
from src.state import StudySession
from src.tools import grade_answers, load_document
from src.workflow import run_study_session


ROOT = Path(__file__).resolve().parents[1]


def sample_chunks():
    path = ROOT / "sample_data" / "sample_notes.md"
    return load_document(path.name, path.read_bytes())


def test_fake_scenario_runs_live_updates_grades_and_builds_downloads() -> None:
    chunks = sample_chunks()
    settings = Settings(model="fake-model", fake_mode=True)
    client = app.make_client(settings, chunks)
    session = StudySession(topic=app.SAMPLE_TOPIC, available_minutes=60)
    updates: list[int] = []

    run_study_session(
        session,
        client,
        document_chunks=chunks,
        on_step=lambda current: updates.append(len(current.agent_log)),
        duplicate_guard=DisabledDuplicateGuard(),
    )

    assert session.status == "completed"
    assert updates == [1, 2, 3, 4, 5, 6]
    assert len(session.quiz) == 7
    assert len(session.flashcards) == 8
    assert len(session.review["rounds"]) == 2
    assert session.review["remaining_issues"] == []

    graded = grade_answers(
        client,
        quiz=session.quiz,
        answers={
            "q1": 0,
            "q2": 1,
            "q3": 2,
            "q4": 0,
            "q5": 2,
            "q6": "Follow linked sibling leaves without returning to the root.",
            "q7": "It contains every column the query needs, so no table-row fetch is required.",
        },
    )
    assert graded["score"] == {"correct": 7, "total": 7}
    assert client.call_count == 7

    notes = app.build_notes_markdown(session)
    assert f"# {app.SAMPLE_TOPIC} — Study Notes" in notes
    assert "Sources:" in notes

    card_rows = list(csv.reader(io.StringIO(app.build_flashcards_csv(session).decode("utf-8"))))
    assert card_rows[0] == ["front", "back"]
    assert len(card_rows) == 9

    quiz_download = json.loads(app.build_quiz_json(session))
    assert quiz_download["topic"] == app.SAMPLE_TOPIC
    assert len(quiz_download["questions"]) == 7


def test_streamlit_sample_run_and_interactive_grading(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LLM_FAKE_MODE", "true")
    monkeypatch.setenv("DEMO_MODE", "false")
    memory_path = tmp_path / "memory.json"
    monkeypatch.setenv("STUDY_MEMORY_PATH", str(memory_path))
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception

    run_button = next(button for button in at.button if button.label == "Run agents")
    run_button.click().run(timeout=30)

    assert not at.exception
    first_history = app.load_sessions(memory_path)
    assert len(first_history) == 1
    assert first_history[0]["topic"] == app.SAMPLE_TOPIC
    assert first_history[0]["score"] is None
    assert "Past sessions" in [item.value for item in at.subheader]
    main_subheaders = [item.value for item in at.subheader if item.value != "Past sessions"]
    assert main_subheaders == [
        "1. Study plan",
        "2. Notes with sources",
        "3. Agent log",
        "4. Quiz",
        "5. Flashcards",
        "6. Reviewer report",
        "7. Downloads",
    ]
    assert len(at.get("download_button")) == 3
    assert len([item for item in at.expander if "Show all decisions" in item.label]) == 2

    question_radios = [item for item in at.radio if item.label.startswith("Q")]
    assert len(question_radios) == 5
    for radio, answer_index in zip(question_radios, [0, 1, 2, 0, 2]):
        radio.set_value(radio.options[answer_index])
    at.text_area[0].set_value("Follow linked sibling leaves without returning to the root.")
    at.text_area[1].set_value("It contains every column the query needs, so no table-row fetch is required.")

    grade_button = next(button for button in at.button if button.label == "Grade my answers")
    grade_button.click().run(timeout=30)

    assert not at.exception
    assert [(metric.label, metric.value) for metric in at.metric] == [
        ("Plan steps", "3"),
        ("Quiz items", "7"),
        ("Flashcards", "8"),
        ("LLM calls", "7"),
        ("Score", "7 / 7"),
    ]
    assert not at.error
    graded_history = app.load_sessions(memory_path)
    assert len(graded_history) == 1
    assert graded_history[0]["session_id"] == first_history[0]["session_id"]
    assert graded_history[0]["score"] == {"correct": 7, "total": 7}
    assert graded_history[0]["weak_areas"] == []

    restarted = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not restarted.exception
    history_markdown = [item.value for item in restarted.sidebar.markdown]
    assert any(app.SAMPLE_TOPIC in value for value in history_markdown)
    assert any("Score 7 / 7" in value for value in history_markdown)


def test_demo_mode_blocks_fourth_run_and_never_writes_history(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LLM_FAKE_MODE", "true")
    monkeypatch.setenv("DEMO_MODE", "true")
    memory_path = tmp_path / "memory.json"
    monkeypatch.setenv("STUDY_MEMORY_PATH", str(memory_path))
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert all(item.label != "Material" for item in at.radio)
    assert len(at.get("file_uploader")) == 0
    assert len(at.text_input) == 1
    assert at.text_input[0].disabled is True

    at.session_state["pending_run"] = {
        "mode": app.MODE_UPLOAD,
        "topic": "Not allowed",
        "level": "beginner",
        "minutes": 30,
        "filename": "notes.md",
        "content": b"Upload should not run in demo mode.",
    }
    at.run(timeout=30)
    assert not at.exception
    assert [item.value for item in at.error] == ["Demo mode only allows the bundled sample notes."]
    assert "demo_runs_used" not in at.session_state

    for run_number in range(1, 4):
        run_button = next(button for button in at.button if button.label == "Run agents")
        assert run_button.disabled is False
        run_button.click().run(timeout=30)
        assert not at.exception
        assert at.session_state["demo_runs_used"] == run_number
        assert len(at.session_state["demo_history"]) == run_number
        assert not memory_path.exists()

    run_button = next(button for button in at.button if button.label == "Run agents")
    assert run_button.disabled is True
    assert any("Demo limit reached" in item.value for item in at.warning)
    assert any("3 / 3" in item.value for item in at.caption)
    assert not memory_path.exists()

    at.session_state["pending_run"] = {
        "mode": app.MODE_SAMPLE,
        "topic": app.SAMPLE_TOPIC,
        "level": "beginner",
        "minutes": 60,
        "filename": None,
        "content": None,
    }
    at.run(timeout=30)
    assert not at.exception
    assert any("Demo limit reached" in item.value for item in at.error)
    assert at.session_state["demo_runs_used"] == 3
    assert len(at.session_state["demo_history"]) == 3
    assert not memory_path.exists()

def test_upload_mode_is_prominent_and_available_in_normal_mode(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LLM_FAKE_MODE", "true")
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("STUDY_MEMORY_PATH", str(tmp_path / "memory.json"))
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    material = next(item for item in at.radio if item.label == "Material")
    assert material.options == [app.MODE_SAMPLE, app.MODE_UPLOAD, app.MODE_TOPIC]
    assert len(at.get("file_uploader")) == 0

    material.set_value(app.MODE_UPLOAD).run(timeout=30)
    assert not at.exception
    assert len(at.get("file_uploader")) == 1
    uploader = at.get("file_uploader")[0]
    assert uploader.label == "Upload PDF, Markdown, or text notes"
    assert "PDF, Markdown, and TXT" in " ".join(item.value for item in at.markdown)


def test_rate_limit_blocks_a_run_even_when_pending_state_bypasses_the_button(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LLM_FAKE_MODE", "true")
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("RATE_LIMIT_USER_ACTIONS", "1")
    monkeypatch.setenv("RATE_LIMIT_IP_ACTIONS", "10")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "600")
    memory_path = tmp_path / "memory.json"
    monkeypatch.setenv("STUDY_MEMORY_PATH", str(memory_path))
    from streamlit.testing.v1 import AppTest

    app._cached_rate_limiter.clear()
    try:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        assert not at.exception
        assert any("Usage guard" in item.value for item in at.caption)

        run_button = next(button for button in at.button if button.label == "Run agents")
        run_button.click().run(timeout=30)
        assert not at.exception
        assert len(app.load_sessions(memory_path)) == 1
        assert any("Rate limit reached for this browser session" in item.value for item in at.warning)

        run_button = next(button for button in at.button if button.label == "Run agents")
        assert run_button.disabled is True

        # Defense in depth: a manually queued run must also be rejected server-side.
        at.session_state["pending_run"] = {
            "mode": app.MODE_SAMPLE,
            "topic": app.SAMPLE_TOPIC,
            "level": "beginner",
            "minutes": 60,
            "filename": None,
            "content": None,
        }
        at.run(timeout=30)
        assert not at.exception
        assert any("Rate limit reached for this browser session" in item.value for item in at.error)
        assert len(app.load_sessions(memory_path)) == 1
    finally:
        app._cached_rate_limiter.clear()


def test_grading_shares_the_rate_limit_and_does_not_call_the_llm_when_blocked(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LLM_FAKE_MODE", "true")
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("RATE_LIMIT_USER_ACTIONS", "1")
    monkeypatch.setenv("RATE_LIMIT_IP_ACTIONS", "10")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "600")
    memory_path = tmp_path / "memory.json"
    monkeypatch.setenv("STUDY_MEMORY_PATH", str(memory_path))
    from streamlit.testing.v1 import AppTest

    app._cached_rate_limiter.clear()
    try:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        run_button = next(button for button in at.button if button.label == "Run agents")
        run_button.click().run(timeout=30)
        assert not at.exception
        session_before = at.session_state["study_session"]
        calls_after_run = at.session_state["llm_client"].call_count

        for radio, answer_index in zip(
            [item for item in at.radio if item.label.startswith("Q")], [0, 1, 2, 0, 2]
        ):
            radio.set_value(radio.options[answer_index])
        at.text_area[0].set_value("An answer that should not be graded while rate limited.")
        at.text_area[1].set_value("Another answer that should not be sent while rate limited.")
        grade_button = next(button for button in at.button if button.label == "Grade my answers")
        grade_button.click().run(timeout=30)

        assert not at.exception
        assert any("Rate limit reached for this browser session" in item.value for item in at.error)
        assert at.session_state["study_session"].grades == session_before.grades
        assert at.session_state["llm_client"].call_count == calls_after_run
        assert app.load_sessions(memory_path)[0]["score"] is None
    finally:
        app._cached_rate_limiter.clear()
