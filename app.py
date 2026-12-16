"""Streamlit UI for StudyKit Agents, a minimal multi-agent study assistant."""

from __future__ import annotations

import csv
import html
import io
import json
import os
import uuid
from pathlib import Path
from typing import Any

import streamlit as st

from src.config import ConfigError, MAX_DEMO_RUNS, Settings, load_dotenv
from src.fake_responses import build_fake_responses
from src.llm import LLMClient, LLMError, build_llm_client
from src.memory import (
    HistoryError,
    load_sessions,
    make_session_record,
    save_session,
    upsert_session,
    weak_area_summary,
)
from src.rate_limit import RateLimitDecision, SlidingWindowRateLimiter
from src.semantic_guard import DisabledDuplicateGuard, SemanticGuardError
from src.state import StudySession
from src.tools import DocumentChunk, DocumentError, grade_answers, load_document
from src.workflow import run_study_session


ROOT = Path(__file__).resolve().parent
SAMPLE_PATH = ROOT / "sample_data" / "sample_notes.md"
MEMORY_PATH = Path(os.environ.get("STUDY_MEMORY_PATH", str(ROOT / "memory.json")))
SETTING_KEYS = (
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "LLM_TIMEOUT_SECONDS",
    "LLM_TEMPERATURE",
    "LLM_FAKE_MODE",
    "DEMO_MODE",
    "RATE_LIMIT_USER_ACTIONS",
    "RATE_LIMIT_IP_ACTIONS",
    "RATE_LIMIT_WINDOW_SECONDS",
)
SAMPLE_TOPIC = "Database indexing: B+ trees and query performance"
MODE_SAMPLE = "Bundled sample — Database indexing"
MODE_UPLOAD = "Upload my notes"
MODE_TOPIC = "Topic only — no document"

APP_CSS = """<style>
.stApp {
  background:
    radial-gradient(circle at 8% 0%, rgba(15, 118, 110, 0.10), transparent 30rem),
    radial-gradient(circle at 95% 18%, rgba(245, 158, 11, 0.08), transparent 26rem),
    #f5f8f7;
}
.block-container { max-width: 1180px; padding-top: 1.7rem; padding-bottom: 4rem; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #edf6f3 0%, #f8fbfa 58%, #f1f7f5 100%);
  border-right: 1px solid #d8e6e1;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.15rem; }
.sidebar-brand { display: flex; align-items: center; gap: .72rem; color: #123b37; font-size: 1.06rem; font-weight: 800; letter-spacing: -.015em; margin-bottom: .25rem; }
.brand-mark { width: 2.15rem; height: 2.15rem; display: grid; place-items: center; border-radius: .72rem; background: linear-gradient(145deg, #0f766e, #115e59); color: #fff; font-size: .78rem; font-weight: 800; letter-spacing: .05em; box-shadow: 0 7px 18px rgba(15, 118, 110, .24); }
.sidebar-copy { color: #58706b; font-size: .88rem; line-height: 1.45; margin: 0 0 1.05rem 0; }
.hero-card { position: relative; overflow: hidden; border-radius: 1.05rem; padding: 1.3rem 1.65rem; margin-bottom: .9rem; color: #f8fafc; background: linear-gradient(125deg, #0b3735 0%, #115e59 56%, #0f766e 100%); box-shadow: 0 12px 34px rgba(13, 59, 58, .14); }
.hero-card::after { content: ""; position: absolute; right: -4rem; top: -7rem; width: 20rem; height: 20rem; border-radius: 50%; background: radial-gradient(circle, rgba(251, 191, 36, .38), rgba(251, 191, 36, 0) 69%); }
.hero-card.compact { padding: 1.15rem 1.45rem; border-radius: 1rem; margin-bottom: .65rem; }
.hero-card.compact::after { width: 12rem; height: 12rem; right: -2rem; top: -5rem; }
.hero-kicker { position: relative; z-index: 1; color: #fcd34d; font-size: .72rem; font-weight: 800; letter-spacing: .15em; text-transform: uppercase; }
.hero-card h1 { position: relative; z-index: 1; max-width: 700px; margin: .3rem 0 .38rem; color: #fff; font-size: clamp(1.65rem, 3vw, 2.3rem); line-height: 1.12; letter-spacing: -.035em; }
.hero-card.compact h1 { margin: .24rem 0 .12rem; font-size: clamp(1.45rem, 2.5vw, 2.05rem); }
.hero-card p { position: relative; z-index: 1; max-width: 720px; margin: 0; color: #d8eeea; font-size: .93rem; line-height: 1.5; }
.hero-card.compact p { font-size: .89rem; }
.hero-chips { position: relative; z-index: 1; display: flex; flex-wrap: wrap; gap: .42rem; margin-top: .75rem; }
.hero-chip { padding: .34rem .66rem; border: 1px solid rgba(255,255,255,.20); border-radius: 999px; background: rgba(255,255,255,.09); color: #f0fdfa; font-size: .76rem; font-weight: 650; }
.feature-card { height: 100%; min-height: 178px; padding: 1.2rem 1.25rem; border: 1px solid #d8e6e1; border-radius: 1rem; background: rgba(255,255,255,.84); box-shadow: 0 9px 26px rgba(15, 47, 44, .045); }
.feature-label { color: #0f766e; font-size: .69rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; }
.feature-card h3 { margin: .55rem 0 .4rem; color: #173b37; font-size: 1.08rem; }
.feature-card p { margin: 0; color: #5a706b; font-size: .9rem; line-height: 1.5; }
.upload-hint { margin: .35rem 0 .55rem; padding: .72rem .78rem; border: 1px dashed #69aaa3; border-radius: .72rem; background: #effbf8; color: #145d56; font-size: .82rem; line-height: 1.42; }
.sample-meta { margin: .35rem 0 .55rem; padding: .68rem .76rem; border-radius: .72rem; background: #eef7f4; color: #365d57; font-size: .82rem; line-height: 1.42; }
.pipeline { display: flex; flex-wrap: wrap; gap: .35rem; align-items: center; color: #47635e; font-size: .76rem; font-weight: 650; margin-top: .15rem; }
.pipeline span { padding: .26rem .48rem; border-radius: 999px; background: #e5f2ef; color: #145e57; }
.session-banner { display: flex; justify-content: space-between; gap: 1rem; align-items: center; margin: .35rem 0 1rem; padding: 1rem 1.15rem; border: 1px solid #d8e6e1; border-radius: 1rem; background: rgba(255,255,255,.88); box-shadow: 0 7px 22px rgba(15,47,44,.04); }
.session-eyebrow { color: #0f766e; font-size: .7rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; }
.session-banner h2 { margin: .25rem 0 .12rem; color: #173b37; font-size: 1.35rem; letter-spacing: -.025em; }
.session-banner p { margin: 0; color: #617773; font-size: .86rem; }
div.stButton > button[kind="primary"], button[kind="primaryFormSubmit"] { background: linear-gradient(135deg, #0f766e, #115e59); border: 0; color: white; font-weight: 750; box-shadow: 0 7px 18px rgba(15,118,110,.2); }
div[data-testid="stMetric"] { padding: .82rem .92rem; border: 1px solid #dce9e5; border-radius: .85rem; background: rgba(255,255,255,.9); box-shadow: 0 5px 16px rgba(15,47,44,.035); }
[data-testid="stFileUploader"] { border-radius: .8rem; }
[data-testid="stFileUploaderDropzone"] { border-color: #89bbb5; background: rgba(255,255,255,.74); }
[data-testid="stExpander"] details { border-color: #d9e7e2; border-radius: .8rem; background: rgba(255,255,255,.74); }
.live-note { margin: -.25rem 0 1rem; color: #617773; }
@media (max-width: 700px) {
  .block-container { padding-top: 1rem; }
  .hero-card { padding: 1.1rem 1.05rem; border-radius: .95rem; }
  .hero-card h1 { font-size: 1.55rem; }
  .hero-card p { font-size: .88rem; }
  .session-banner { align-items: flex-start; flex-direction: column; }
}
</style>"""


def _topic_from_filename(filename: str) -> str:
    """Create a readable default topic from an uploaded file name."""
    stem = Path(filename).stem.replace("_", " ").replace("-", " ")
    cleaned = " ".join(stem.split())
    if not cleaned:
        return "Uploaded study notes"
    return cleaned[0].upper() + cleaned[1:]


def _render_hero(*, compact: bool = False) -> None:
    if compact:
        st.markdown(
            """
            <section class="hero-card compact">
              <div class="hero-kicker">Agent workspace</div>
              <h1>Your study session</h1>
              <p>Four specialist agents collaborate in this multi-agent workflow while you follow the work.</p>
            </section>
            """,
            unsafe_allow_html=True,
        )
        return
    st.markdown(
        """
        <section class="hero-card">
          <div class="hero-kicker">Multi-agent · one study session</div>
          <h1>Turn your notes into a focused study kit.</h1>
          <p>Plan what matters, get source-backed explanations, practice with a quiz, and review mistakes—with every agent step visible.</p>
          <div class="hero-chips">
            <span class="hero-chip">Planner</span>
            <span class="hero-chip">Researcher</span>
            <span class="hero-chip">Quiz</span>
            <span class="hero-chip">Reviewer</span>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _render_landing_cards(demo_mode: bool) -> None:
    if demo_mode:
        cards = [
            ("01 · Bundled", "Database indexing sample", "Try a balanced explanation of B+ trees, composite indexes, covering indexes, and query planning."),
            ("02 · Private", "Browser-only history", "Demo sessions stay in this browser and disappear when the session ends."),
            ("03 · Bounded", "Three runs per visitor", "The workflow call budget and the public-demo run limit both stop clearly."),
        ]
    else:
        cards = [
            ("01 · Try it now", "Bundled database guide", "A ready-made study guide on B+ tree database indexes and query performance."),
            ("02 · Bring material", "Upload your own notes", "Choose PDF, Markdown, or TXT in the sidebar, then let the agents turn it into a study kit."),
            ("03 · Explore a topic", "Study without a document", "Generate a plan and notes for a topic; model-generated explanations are clearly labelled."),
        ]
    columns = st.columns(3)
    for column, (label, title, body) in zip(columns, cards):
        column.markdown(
            f"""
            <article class="feature-card">
              <div class="feature-label">{html.escape(label)}</div>
              <h3>{html.escape(title)}</h3>
              <p>{html.escape(body)}</p>
            </article>
            """,
            unsafe_allow_html=True,
        )


def settings_from_sources() -> Settings:
    """Read local .env and environment values, then let Streamlit secrets override them."""

    # Real environment variables win, which keeps tests and deployments easy to override.
    load_dotenv(ROOT / ".env", override=False)
    values = dict(os.environ)
    try:
        secrets = st.secrets
        for key in SETTING_KEYS:
            if key in secrets and str(secrets[key]).strip():
                values[key] = str(secrets[key]).strip()
    except Exception:
        pass
    return Settings.from_env(values)


def make_client(settings: Settings, chunks: list[DocumentChunk] | None) -> LLMClient:
    if settings.fake_mode:
        return build_llm_client(settings, fake_responses=build_fake_responses(chunks))
    return build_llm_client(settings)


@st.cache_resource(show_spinner=False, max_entries=8)
def _cached_rate_limiter(
    user_limit: int, ip_limit: int, window_seconds: int
) -> SlidingWindowRateLimiter:
    """Share limiter state across reruns and browser sessions in this process."""

    return SlidingWindowRateLimiter(
        user_limit=user_limit,
        ip_limit=ip_limit,
        window_seconds=window_seconds,
    )


def get_rate_limiter(settings: Settings) -> SlidingWindowRateLimiter:
    return _cached_rate_limiter(
        settings.rate_limit_user_actions,
        settings.rate_limit_ip_actions,
        settings.rate_limit_window_seconds,
    )


def _rate_limit_visitor_id() -> str:
    """Give this anonymous browser session a random, non-personal bucket key."""

    visitor_id = st.session_state.get("rate_limit_visitor_id")
    if not isinstance(visitor_id, str) or not visitor_id:
        visitor_id = uuid.uuid4().hex
        st.session_state.rate_limit_visitor_id = visitor_id
    return visitor_id


def _rate_limit_ip() -> str:
    """Read the client address supplied by Streamlit's request context."""

    try:
        value = st.context.ip_address
    except Exception:
        return "unknown"
    if value is None or not str(value).strip():
        return "unknown"
    return str(value).strip()


def _rate_limit_check(settings: Settings) -> RateLimitDecision:
    return get_rate_limiter(settings).check(
        user_id=_rate_limit_visitor_id(),
        ip_address=_rate_limit_ip(),
    )


def _consume_rate_limit(settings: Settings) -> RateLimitDecision:
    return get_rate_limiter(settings).consume(
        user_id=_rate_limit_visitor_id(),
        ip_address=_rate_limit_ip(),
    )


def _format_duration(seconds: int) -> str:
    minutes, remainder = divmod(max(1, int(seconds)), 60)
    parts: list[str] = []
    if minutes:
        parts.append(f"{minutes} minute{'s' if minutes != 1 else ''}")
    if remainder:
        parts.append(f"{remainder} second{'s' if remainder != 1 else ''}")
    return " ".join(parts)


def _rate_limit_message(decision: RateLimitDecision) -> str:
    if decision.limited_by == "ip":
        scope = "this IP address"
        limit = decision.ip_limit
    else:
        scope = "this browser session"
        limit = decision.user_limit
    window = _format_duration(decision.window_seconds)
    retry = _format_duration(decision.retry_after_seconds)
    return (
        f"Rate limit reached for {scope}: at most {limit} agent or grading "
        f"action{'s' if limit != 1 else ''} per {window}. Try again in {retry}."
    )


def _history_for_settings(settings: Settings) -> list[dict[str, Any]]:
    if settings.demo_mode:
        return list(st.session_state.get("demo_history", []))
    return load_sessions(MEMORY_PATH)


def _remember_session(session: StudySession, settings: Settings) -> list[dict[str, Any]]:
    """Update one browser-only demo record or one atomic local JSON record."""

    record = make_session_record(session)
    if settings.demo_mode:
        history = upsert_session(list(st.session_state.get("demo_history", [])), record)
        st.session_state.demo_history = history
        return history
    return save_session(record, MEMORY_PATH)


def _display_topic(value: Any) -> str:
    return " ".join(str(value).split())[:80]


def plan_markdown(session: StudySession) -> str:
    if not session.plan:
        return "### Study plan\n\nWaiting for Planner..."
    lines = ["### Study plan"]
    for step in session.plan:
        lines.append(
            f"**{step['step']}. {step['title']}** · {step['minutes']} minutes  \n"
            f"Goal: {step['goal']}"
        )
    return "\n\n".join(lines)


def notes_markdown(session: StudySession) -> str:
    if not session.notes:
        return "### Notes with sources\n\nWaiting for Researcher..."
    lines = ["### Notes with sources"]
    for note in session.notes:
        lines.append(f"**{note['step']}. {note['title']}**\n\n{note['content']}")
        if note.get("generated"):
            lines.append(f"> {note['label']}")
        elif note.get("sources"):
            refs = []
            for source in note["sources"]:
                page = f", page {source['page']}" if source.get("page") is not None else ""
                refs.append(f"{source['source']} ({source['chunk_id']}{page})")
            lines.append("Sources: " + "; ".join(refs))
        else:
            lines.append("_No relevant excerpt was found in the uploaded document for this step._")
    return "\n\n".join(lines)


def agent_log_markdown(session: StudySession) -> str:
    if not session.agent_log:
        return "### Live agent log\n\nNo agent has reported yet."
    lines = ["### Live agent log"]
    for entry in session.agent_log:
        lines.append(
            f"**{entry.agent}** · {entry.action}  \n"
            f"{entry.summary}  \n"
            f"LLM calls so far: {entry.llm_calls}"
        )
    return "\n\n".join(lines)


def build_notes_markdown(session: StudySession) -> str:
    lines = [f"# {session.topic} — Study Notes", "", "## Study plan", ""]
    for step in session.plan:
        lines.append(f"{step['step']}. **{step['title']}** ({step['minutes']} min): {step['goal']}")
    lines.extend(["", "## Notes", ""])
    for note in session.notes:
        lines.extend([f"### {note['step']}. {note['title']}", "", note["content"], ""])
        if note.get("generated"):
            lines.append(f"> {note['label']}")
        elif note.get("sources"):
            refs = []
            for source in note["sources"]:
                page = f", page {source['page']}" if source.get("page") is not None else ""
                refs.append(f"{source['source']} ({source['chunk_id']}{page})")
            lines.append("Sources: " + "; ".join(refs))
        else:
            lines.append("_No relevant excerpt was found in the uploaded document for this step._")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def build_flashcards_csv(session: StudySession) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["front", "back"])
    for card in session.flashcards:
        writer.writerow([card["front"], card["back"]])
    return buffer.getvalue().encode("utf-8")


def build_quiz_json(session: StudySession) -> bytes:
    payload = {"topic": session.topic, "questions": session.quiz}
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def _execute_pending_run(
    pending: dict[str, Any],
    plan_slot: Any,
    notes_slot: Any,
    log_slot: Any,
) -> None:
    chunks: list[DocumentChunk] | None = None
    client: LLMClient | None = None
    session: StudySession | None = None
    error_message = ""
    try:
        settings = settings_from_sources()
        if settings.demo_mode and pending["mode"] != MODE_SAMPLE:
            raise ValueError("Demo mode only allows the bundled sample notes.")
        if settings.demo_mode:
            used_runs = st.session_state.get("demo_runs_used", 0)
            if not isinstance(used_runs, int) or used_runs < 0:
                used_runs = 0
            if used_runs >= MAX_DEMO_RUNS:
                raise ValueError(
                    f"Demo limit reached: this browser session allows {MAX_DEMO_RUNS} agent runs."
                )
        if pending["mode"] not in (MODE_SAMPLE, MODE_UPLOAD, MODE_TOPIC):
            raise ValueError("Unknown study material mode.")

        # Reserve capacity before document parsing, embeddings, or LLM calls.
        rate_decision = _consume_rate_limit(settings)
        if not rate_decision.allowed:
            raise ValueError(_rate_limit_message(rate_decision))
        if settings.demo_mode:
            st.session_state.demo_runs_used = used_runs + 1

        if pending["mode"] == MODE_SAMPLE:
            chunks = load_document(SAMPLE_PATH.name, SAMPLE_PATH.read_bytes())
        elif pending["mode"] == MODE_UPLOAD:
            chunks = load_document(pending["filename"], pending["content"])

        client = make_client(settings, chunks)
        session = StudySession(
            topic=pending["topic"],
            level=pending["level"],
            available_minutes=pending["minutes"],
        )
        recent_weak_areas = weak_area_summary(_history_for_settings(settings))

        def on_step(current: StudySession) -> None:
            plan_slot.markdown(plan_markdown(current))
            notes_slot.markdown(notes_markdown(current))
            log_slot.markdown(agent_log_markdown(current))

        log_slot.markdown(
            "### Live agent log\n\nStarting Planner, Researcher, Quiz, and Reviewer..."
        )
        run_study_session(
            session,
            client,
            document_chunks=chunks,
            weak_areas=recent_weak_areas,
            on_step=on_step,
            duplicate_guard=DisabledDuplicateGuard() if settings.fake_mode else None,
        )
        if session.status == "completed":
            try:
                _remember_session(session, settings)
            except HistoryError as exc:
                error_message = str(exc)
    except (DocumentError, ConfigError, LLMError, SemanticGuardError, ValueError) as exc:
        error_message = str(exc)
        if session is not None and client is not None:
            session.llm_calls = client.call_count
        if session is not None:
            log_slot.markdown(agent_log_markdown(session))

    st.session_state.study_session = session
    st.session_state.llm_client = client
    st.session_state.ui_error = error_message or None
    st.session_state.pending_run = None
    st.rerun()


def _render_plan(session: StudySession) -> None:
    st.subheader("1. Study plan")
    for step in session.plan:
        with st.container(border=True):
            st.markdown(f"**{step['step']}. {step['title']}**")
            st.caption(f"Suggested time: {step['minutes']} minutes")
            st.write(f"Goal: {step['goal']}")


def _render_notes(session: StudySession) -> None:
    st.subheader("2. Notes with sources")
    for note in session.notes:
        with st.container(border=True):
            st.markdown(f"#### {note['step']}. {note['title']}")
            st.write(note["content"])
            if note.get("generated"):
                st.warning(note["label"])
            elif note.get("sources"):
                refs = []
                for source in note["sources"]:
                    page = f", page {source['page']}" if source.get("page") is not None else ""
                    refs.append(f"{source['source']} — {source['chunk_id']}{page}")
                st.caption("Sources: " + "; ".join(refs))
            else:
                st.caption("No relevant excerpt was found in the uploaded document for this step.")


def _render_agent_log(session: StudySession) -> None:
    st.subheader("3. Agent log")
    for entry in session.agent_log:
        with st.container(border=True):
            st.markdown(f"**{entry.agent}** · {entry.action}")
            st.write(entry.summary)
            st.caption(f"LLM calls so far: {entry.llm_calls} · {entry.timestamp}")


def _render_quiz(session: StudySession, client: LLMClient | None) -> None:
    st.subheader("4. Quiz")
    question_by_id = {item["id"]: item for item in session.quiz}

    if session.grades:
        score = session.grades["score"]
        st.metric("Score", f"{score['correct']} / {score['total']}")
        for result in session.grades["results"]:
            question = question_by_id[result["item_id"]]
            with st.container(border=True):
                st.markdown(f"**{result['item_id'].upper()} · {question['question']}**")
                if result["type"] == "mcq":
                    selected = result.get("selected_answer")
                    selected_text = (
                        question["options"][selected]
                        if isinstance(selected, int) and 0 <= selected < len(question["options"])
                        else "No answer selected"
                    )
                    st.write(f"Your answer: {selected_text}")
                else:
                    st.write(f"Your answer: {result.get('selected_answer') or 'No answer submitted'}")
                st.write(f"Expected answer: {result['correct_answer']}")
                if result["correct"]:
                    st.success(result["feedback"])
                else:
                    st.error(result["feedback"])
        return

    answers: dict[str, int | str | None] = {}
    with st.form(f"quiz_form_{session.session_id}", clear_on_submit=False):
        for question in session.quiz:
            label = (
                f"{question['id'].upper()} · {question['question']} "
                f"(step {question['step']}, {question['difficulty']})"
            )
            widget_key = f"quiz_answer_{session.session_id}_{question['id']}"
            if question["type"] == "mcq":
                options = [f"{chr(65 + index)}. {text}" for index, text in enumerate(question["options"])]
                answers[question["id"]] = st.radio(
                    label,
                    options=list(range(len(options))),
                    format_func=lambda index, labels=options: labels[index],
                    index=None,
                    key=widget_key,
                )
            else:
                answers[question["id"]] = st.text_area(label, key=widget_key)
        submitted = st.form_submit_button("Grade my answers", type="primary")

    if submitted:
        if client is None:
            st.error("The model client is unavailable. Run the study session again.")
            return
        try:
            settings = settings_from_sources()
        except ConfigError as exc:
            st.error(f"Grading is unavailable: {exc}")
            return
        rate_decision = _consume_rate_limit(settings)
        if not rate_decision.allowed:
            st.error(_rate_limit_message(rate_decision))
            return
        try:
            session.grades = grade_answers(client, quiz=session.quiz, answers=answers)
            session.add_agent_log(
                "Grader",
                "graded submitted answers",
                f"Score: {session.grades['score']['correct']} / {session.grades['score']['total']}.",
                llm_calls=client.call_count,
            )
            try:
                _remember_session(session, settings)
            except HistoryError as exc:
                st.session_state.ui_error = f"Answers were graded, but history was not updated: {exc}"
            st.rerun()
        except LLMError as exc:
            session.llm_calls = client.call_count
            session.add_agent_log(
                "Grader",
                "stopped after an LLM error",
                str(exc)[:240],
                llm_calls=client.call_count,
            )
            st.error(f"Grading failed: {exc}")


def _render_flashcards(session: StudySession) -> None:
    st.subheader("5. Flashcards")
    for card in session.flashcards:
        with st.expander(f"{card['id'].upper()} · {card['front']}"):
            st.write(card["back"])
            st.caption(f"Step {card['step']} · {card['difficulty']}")


def _render_review(session: StudySession) -> None:
    st.subheader("6. Reviewer report")
    review = session.review
    if not review:
        return
    for round_report in review.get("rounds", []):
        st.markdown(
            f"**Round {round_report['round']}:** "
            f"{round_report['passed_count']} / {round_report['reviewed_count']} passed."
        )
        with st.expander(f"Show all decisions from round {round_report['round']}"):
            for result in round_report["results"]:
                st.markdown(
                    f"- **{result['item_id']} · {result['status'].upper()}** — {result['reason']}"
                )
    guard = review.get("semantic_guard", {})
    if guard.get("status") == "completed":
        st.markdown("**Local semantic guard**")
        st.caption(
            f"Ran {guard['model']} on this machine before accepting items. "
            f"Strong embedding threshold: {guard['similarity_threshold']:.2f}; "
            f"hybrid lexical threshold: {guard['hybrid_threshold']:.2f}."
        )
        for guard_round in guard.get("rounds", []):
            flagged = guard_round.get("flagged", [])
            if flagged:
                details = "; ".join(
                    f"{finding['item_id']} ≈ {finding['duplicate_of']} "
                    f"({finding['similarity']:.2f})"
                    for finding in flagged
                )
                st.warning(f"Guard round {guard_round['round']}: {details}")
            else:
                st.caption(f"Guard round {guard_round['round']}: no likely duplicates found.")
    remaining = review.get("remaining_issues", [])
    if remaining:
        st.warning("Unresolved after the one allowed revision: " + "; ".join(
            f"{item['item_id']}: {item['reason']}" for item in remaining
        ))
    else:
        st.success("No unresolved review or semantic-guard issues remain after the allowed review loop.")
    st.caption(
        "The Reviewer is an LLM and the local duplicate check is a similarity heuristic. "
        "Both can make mistakes, so check important facts against the source."
    )


def _render_downloads(session: StudySession) -> None:
    st.subheader("7. Downloads")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button(
            "Download notes (.md)",
            data=build_notes_markdown(session).encode("utf-8"),
            file_name="study_notes.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with col2:
        st.download_button(
            "Download flashcards (.csv)",
            data=build_flashcards_csv(session),
            file_name="flashcards.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col3:
        st.download_button(
            "Download quiz (.json)",
            data=build_quiz_json(session),
            file_name="quiz.json",
            mime="application/json",
            use_container_width=True,
        )


def _render_final_session(session: StudySession, client: LLMClient | None) -> None:
    safe_topic = html.escape(session.topic)
    safe_level = html.escape(session.level.title())
    st.markdown(
        f"""
        <section class="session-banner">
          <div>
            <div class="session-eyebrow">Current study session</div>
            <h2>{safe_topic}</h2>
            <p>{safe_level} · {session.available_minutes} minutes · Planner → Researcher → Quiz → Reviewer</p>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric("Plan steps", len(session.plan))
    metric_columns[1].metric("Quiz items", len(session.quiz))
    metric_columns[2].metric("Flashcards", len(session.flashcards))
    metric_columns[3].metric("LLM calls", session.llm_calls)
    if session.status == "failed":
        st.error("The run stopped with an error. Completed steps are shown below; details are in the agent log.")
    if session.plan:
        _render_plan(session)
    if session.notes:
        _render_notes(session)
    if session.agent_log:
        _render_agent_log(session)
    if session.quiz:
        _render_quiz(session, client)
    if session.flashcards:
        _render_flashcards(session)
    if session.review:
        _render_review(session)
    if session.flashcards or session.quiz:
        _render_downloads(session)


def _render_past_sessions(demo_mode: bool) -> None:
    history = (
        list(st.session_state.get("demo_history", []))
        if demo_mode
        else load_sessions(MEMORY_PATH)
    )
    st.divider()
    st.subheader("Past sessions")
    if not history:
        st.caption("No completed sessions yet.")
    else:
        for record in history:
            topic = _display_topic(record.get("topic", "Untitled"))
            score = record.get("score")
            score_text = "Not graded"
            if isinstance(score, dict):
                correct, total = score.get("correct"), score.get("total")
                if isinstance(correct, int) and isinstance(total, int):
                    score_text = f"Score {correct} / {total}"
            st.markdown(f"- {topic} · {score_text}")
    if demo_mode:
        st.caption("Demo history stays in this browser session only.")
    else:
        st.caption("Saved locally on this computer. The latest 10 sessions are kept.")


def _sidebar(demo_mode: bool = False, settings: Settings | None = None) -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
              <span class="brand-mark">SK</span>
              <span>StudyKit Agents</span>
            </div>
            <p class="sidebar-copy">Choose your notes and settings, then let four specialist agents collaborate in a multi-agent workflow to build your study kit.</p>
            """,
            unsafe_allow_html=True,
        )
        if demo_mode:
            mode = MODE_SAMPLE
            used_runs = st.session_state.get("demo_runs_used", 0)
            if not isinstance(used_runs, int) or used_runs < 0:
                used_runs = 0
            demo_limit_reached = used_runs >= MAX_DEMO_RUNS
            st.success("Public demo: bundled Database indexing guide.")
            st.caption(f"Demo runs used: {used_runs} / {MAX_DEMO_RUNS}")
        else:
            mode = st.radio(
                "Material",
                [MODE_SAMPLE, MODE_UPLOAD, MODE_TOPIC],
                key="material_mode",
            )
            demo_limit_reached = False

        rate_decision = _rate_limit_check(settings) if settings is not None else None
        rate_limit_reached = rate_decision is not None and not rate_decision.allowed
        limit_reached = demo_limit_reached or rate_limit_reached

        with st.form("study_setup"):
            if mode == MODE_SAMPLE:
                if demo_mode:
                    topic = SAMPLE_TOPIC
                    st.text_input(
                        "Topic",
                        value=topic,
                        disabled=True,
                        key="topic_demo",
                    )
                else:
                    topic = st.text_input(
                        "Topic",
                        value=SAMPLE_TOPIC,
                        key="topic_sample",
                    )
                st.markdown(
                    """
                    <div class="sample-meta">
                      <strong>Included guide</strong><br>
                      7 concise sections on B+ trees, range scans, composite and covering indexes, and query planning.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                uploaded = None
            elif mode == MODE_UPLOAD:
                uploaded = st.file_uploader(
                    "Upload PDF, Markdown, or text notes",
                    type=["pdf", "md", "txt"],
                    help="Maximum 2 MB. Markdown and text files must be UTF-8.",
                )
                st.markdown(
                    """
                    <div class="upload-hint">
                      Drop a file here or browse. PDF, Markdown, and TXT are supported up to 2 MB.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                topic = st.text_input(
                    "Topic",
                    placeholder="Optional — leave blank to use the file name",
                    key="topic_upload",
                )
            else:
                topic = st.text_input(
                    "Topic",
                    placeholder="For example: Operating-system scheduling",
                    key="topic_only",
                )
                uploaded = None
                st.caption("Notes will be model-generated and clearly labelled for verification.")

            setting_columns = st.columns(2)
            with setting_columns[0]:
                level = st.selectbox("Level", ["beginner", "intermediate"])
            with setting_columns[1]:
                minutes = st.number_input(
                    "Available minutes",
                    min_value=15,
                    max_value=240,
                    value=60,
                    step=15,
                )
            submitted = st.form_submit_button(
                "Run agents",
                type="primary",
                use_container_width=True,
                disabled=limit_reached,
            )

        if demo_mode and demo_limit_reached:
            st.warning(
                f"Demo limit reached: this browser session allows {MAX_DEMO_RUNS} agent runs. "
                "Use a new browser session to try again."
            )
        if rate_limit_reached and rate_decision is not None:
            st.warning(_rate_limit_message(rate_decision))

        if submitted:
            if demo_limit_reached:
                st.warning(
                    f"Demo limit reached: this browser session allows {MAX_DEMO_RUNS} agent runs."
                )
                return
            if rate_limit_reached and rate_decision is not None:
                st.warning(_rate_limit_message(rate_decision))
                return
            if mode == MODE_UPLOAD and uploaded is None:
                st.error("Choose a PDF, Markdown, or text file.")
                return
            topic_for_run = topic.strip()
            if mode == MODE_UPLOAD and not topic_for_run and uploaded is not None:
                topic_for_run = _topic_from_filename(uploaded.name)
            if not topic_for_run:
                st.error("Enter a study topic or upload notes so one can be derived from the file name.")
                return
            st.session_state.study_session = None
            st.session_state.llm_client = None
            st.session_state.ui_error = None
            st.session_state.pending_run = {
                "mode": mode,
                "topic": topic_for_run,
                "level": level,
                "minutes": int(minutes),
                "filename": uploaded.name if uploaded is not None else None,
                "content": uploaded.getvalue() if uploaded is not None else None,
            }
            st.rerun()

        if rate_decision is not None:
            window = _format_duration(rate_decision.window_seconds)
            st.caption(
                "Usage guard · "
                f"{rate_decision.user_remaining}/{rate_decision.user_limit} browser actions left · "
                f"{rate_decision.ip_remaining}/{rate_decision.ip_limit} IP actions left · "
                f"sliding {window} window"
            )
        _render_past_sessions(demo_mode)
        st.divider()
        st.markdown(
            """
            <div class="pipeline">
              <span>Planner</span>→<span>Researcher</span>→<span>Quiz</span>→<span>Reviewer</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("One shared session · at most ten LLM attempts · one bounded revision round")

def main() -> None:
    st.set_page_config(
        page_title="StudyKit Agents",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)
    app_settings: Settings | None = None
    try:
        app_settings = settings_from_sources()
    except ConfigError:
        pass
    demo_mode = app_settings.demo_mode if app_settings is not None else False
    _sidebar(demo_mode, app_settings)

    pending = st.session_state.get("pending_run")
    if pending:
        _render_hero(compact=True)
        st.subheader("Live agent run")
        st.markdown(
            '<p class="live-note">The plan, sourced notes, and live agent log update as each role finishes.</p>',
            unsafe_allow_html=True,
        )
        plan_slot = st.empty()
        notes_slot = st.empty()
        log_slot = st.empty()
        plan_slot.markdown("### Study plan\n\nWaiting for Planner...")
        notes_slot.markdown("### Notes with sources\n\nWaiting for Researcher...")
        _execute_pending_run(pending, plan_slot, notes_slot, log_slot)
        return

    error_message = st.session_state.get("ui_error")
    session = st.session_state.get("study_session")
    if session is None:
        _render_hero()
        if error_message:
            st.error(error_message)
        if demo_mode:
            st.info(
                "Demo mode is ready. Select **Run agents** to try the bundled Database indexing sample. "
                f"Each browser session can run it up to {MAX_DEMO_RUNS} times, and history is not written to disk."
            )
        else:
            st.info(
                "Use the sidebar to try the bundled Database indexing guide, **upload your own PDF/Markdown/TXT notes**, "
                "or study a topic without a document. Select **Run agents** to start."
            )
        _render_landing_cards(demo_mode)
        return

    _render_hero(compact=True)
    if error_message:
        st.error(error_message)
    client = st.session_state.get("llm_client")
    _render_final_session(session, client)


if __name__ == "__main__":
    main()
