<div align="center">

# StudyKit Agents

### Turn your notes into a focused study kit.

**A minimal multi-agent LLM study workspace: four specialist agents plan, explain with citations, quiz, review, and remember mistakes.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![DeepSeek](https://img.shields.io/badge/LLM-DeepSeek-4D6BFE?style=for-the-badge)](https://www.deepseek.com/)
[![Tests](https://img.shields.io/badge/tests-82%20passed-0F766E?style=for-the-badge&logo=pytest&logoColor=white)](#testing)

[Features](#features) · [Architecture](#architecture) · [Quick start](#quick-start) · [Evaluation](#evaluation) · [What I learned](#what-i-learned) · [Project layout](#project-layout)

</div>

![StudyKit Agents home screen](docs/screenshots/app-home.jpg)

> **Status:** local-first portfolio project. A public Streamlit demo is not deployed yet; the included Demo Mode is ready for deployment.

## Overview

**StudyKit Agents** is a minimal multi-agent study assistant that turns study material into an active-learning kit. Choose the bundled **Database Indexing: B+ Trees and Query Performance** guide, upload your own notes, or enter a topic without a document. Four specialist agents then work through one visible study session to produce a plan, cited notes, practice questions, flashcards, grading feedback, and a review report.

The project is deliberately small: a **Streamlit** interface, **plain Python orchestration**, **TF-IDF retrieval**, **DeepSeek** chat completions, and optional local JSON history. No vector database, embedding service, or agent framework is required.

| Study modes | Specialist agents | Practice per run | Visible safeguards |
| --- | ---: | --- | --- |
| Sample · Upload · Topic only | 4 | 5 MCQs + 2 short answers + 8 flashcards | Source IDs · call budget · one revision round |

## Features

| | What you get | Why it matters |
| --- | --- | --- |
| 📚 | **Three ways to study** | Use the bundled database guide, upload a PDF/Markdown/TXT file up to 2 MB, or study a topic without a document. |
| 🧭 | **A focused plan** | The Planner turns your topic, level, available minutes, and recent weak areas into an ordered set of study steps. |
| 🔎 | **Notes with sources** | The Researcher cites supplied document chunks; the UI shows the source name, chunk ID, and page when available. |
| 🧠 | **Retrieval practice** | Every run creates five multiple-choice questions, two short-answer questions, and eight flashcards. |
| ✅ | **Bounded self-review** | The Reviewer checks every generated item. Failed items get at most one replacement and re-review round. |
| 📝 | **Practice feedback** | Multiple-choice answers are graded deterministically; short answers receive batched LLM feedback. |
| 📤 | **Useful exports** | Download notes as Markdown, flashcards as CSV, and the quiz as JSON. |
| 🔁 | **Lightweight memory** | In normal local mode, recent sessions and weak areas are saved to an ignored `memory.json` for the next Planner call. |
| 🎨 | **Polished workspace** | A responsive teal theme, compact hero, clear upload state, agent cards, session metrics, and readable progress views. |
| 🛡️ | **Safe public-demo mode** | The deployed-demo option fixes the sample, disables uploads, allows three runs per browser session, and writes no visitor history. |

## Architecture

```mermaid
flowchart LR
    subgraph UI["Streamlit workspace"]
        direction TB
        A["Choose material<br/>sample · upload · topic"] --> B["Level · minutes"]
    end

    subgraph CORE["Plain Python orchestration"]
        direction TB
        W["workflow.py<br/>order · schemas · budgets · one revision round"]
        S[("StudySession<br/>shared state · agent log · outputs")]
    end

    B --> W
    W --> P["Planner<br/>ordered study plan"]
    W --> D["tools.py<br/>document loader + TF-IDF search"]
    D --> R["Researcher<br/>sourced notes + chunk IDs"]
    P --> R
    P --> S
    R --> Q["Quiz<br/>5 MCQs · 2 short answers · 8 flashcards"]
    Q --> V["Reviewer<br/>pass or fail every generated item"]
    V -->|"failed items · at most one round"| Q
    R --> S
    Q --> S
    V --> S
    S --> G["Grade answers<br/>MCQ rules + batched short-answer feedback"]
    G --> M[("memory.json<br/>recent weak areas")]
    S --> X["Download notes · flashcards · quiz"]
    M -.->|"next Planner call"| W

    classDef role fill:#0f766e,stroke:#0b3735,color:#ffffff,stroke-width:2px;
    classDef state fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:2px;
    classDef support fill:#e0f2f1,stroke:#0f766e,color:#134e4a,stroke-width:1px;
    class P,R,Q,V role;
    class S,M state;
    class W,D,G,X support;
    style UI fill:#ecfdf5,stroke:#5eead4,color:#134e4a
    style CORE fill:#f0fdfa,stroke:#99f6e4,color:#134e4a
```

These are **four specialist agents inside one multi-agent workflow**, not four autonomous services. Each role has its own prompt, inputs, structured output, and validation. Ordinary Python code coordinates them and owns the hard limits: output counts, schemas, the ten-attempt LLM cap, and the single replacement round.

| Agent | Responsibility | Guardrail |
| --- | --- | --- |
| **Planner** | Builds an ordered plan from the topic, level, time budget, and weak-area summary. | Output is validated before any notes are written. |
| **Researcher** | Writes one grounded explanation per step and cites the supporting chunks. | Citations must reference excerpts supplied in that request; missing evidence is reported honestly. |
| **Quiz** | Creates the fixed practice set: 5 MCQs, 2 short-answer questions, and 8 flashcards. | Counts and item schemas are checked in code. |
| **Reviewer** | Reviews every generated question, answer key, explanation, and flashcard. | Failed items return to Quiz once; remaining issues are shown in the report. |

> The Reviewer is also an LLM and can miss mistakes. Check important facts against the original source.

## Tech stack

| Layer | Choice | Role in StudyKit Agents |
| --- | --- | --- |
| Interface | **Streamlit + custom CSS** | Single-page study workspace, uploads, progress display, quiz grading, exports, and local history. |
| Orchestration | **Python multi-agent state machine** | Explicit role order, shared `StudySession`, validation, budgets, and bounded revision. |
| Retrieval | **scikit-learn TF-IDF** | Selects up to three relevant chunks for each plan step. |
| Documents | **pypdf + UTF-8 readers** | Extracts text from PDF, Markdown, and TXT; enforces the 2 MB upload limit. |
| Model provider | **DeepSeek API** | OpenAI-compatible JSON responses through one small wrapper; a deterministic fake mode powers key-free tests. |
| Memory | **Atomic local JSON** | Keeps the latest ten compact session summaries and the three most recent weak-area summaries. |
| Quality | **pytest** | **82 passing tests** cover validation, workflow limits, grading, memory, evaluation, tools, and Streamlit UI behavior. |

## Quick start

**Prerequisite:** Python 3.11 or newer. A DeepSeek API key is needed for live model calls; offline demo mode works without one.

```powershell
git clone https://github.com/miltonbabu/studykit-agents.git
cd studykit-agents
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Open .env and replace your-deepseek-api-key with your real key.
streamlit run app.py
```

Open **http://localhost:8501**. To try the UI without an API key, set `LLM_FAKE_MODE=true` in `.env` or run:

```powershell
$env:LLM_FAKE_MODE = "true"
streamlit run app.py
```

### Configuration

Real environment variables override `.env`; Streamlit secrets override both.

| Setting | Default | Purpose |
| --- | --- | --- |
| `LLM_BASE_URL` | `https://api.deepseek.com` | OpenAI-compatible API base URL. |
| `LLM_API_KEY` | placeholder only | Your DeepSeek secret. **Never commit the real key.** |
| `LLM_MODEL` | `deepseek-chat` | Model used by all four roles. |
| `LLM_TIMEOUT_SECONDS` | `120` | Timeout for one provider request. |
| `LLM_TEMPERATURE` | `0.2` | Generation temperature. |
| `LLM_FAKE_MODE` | `false` | Deterministic offline responses for demos and tests. |
| `DEMO_MODE` | `false` | Enables the safer public-demo behavior. |

## Using the app

1. **Choose material in the sidebar.** The default is the included database-indexing guide. Select **Upload my notes** for PDF, Markdown, or UTF-8 TXT up to 2 MB. The topic field is optional for uploads; when blank, the app derives a topic from the filename. Select **Topic only — no document** to study without a source file.
2. **Set the session.** Choose `beginner` or `intermediate` and an available time between 15 and 240 minutes.
3. **Select Run agents.** The workspace shows each role as it completes, including the plan, sourced notes, live log, and cumulative LLM calls.
4. **Practice and review.** Answer the quiz, select **Grade my answers**, expand flashcards, inspect the Reviewer report, and download the generated study kit.

The bundled [database-indexing guide](sample_data/sample_notes.md) has seven concise sections covering B+ tree structure, range scans, rebalancing, clustered and covering indexes, query planning, and index design. A real DeepSeek run on this sample produced **6 plan steps, 7 quiz items, 8 flashcards, and 4 LLM calls**, with all **15 Reviewer checks passing in round one**.

Uploads are enabled in normal local mode. When a run starts, uploaded text is processed in the Streamlit session and relevant excerpts are sent to the configured LLM provider; the file itself is not added to `memory.json`. The public-demo preset hides the selector and always uses the bundled guide.

## Evaluation

The project includes a small, honest comparison with a simpler alternative. Five fixed passages were tested with the same DeepSeek model and temperature `0.2`: `self_attention`, `gradient_descent`, `bplus_tree_indexes`, `cpu_scheduling`, and `tcp_reliability`.

- **Multi-agent:** Planner → Researcher → Quiz → Reviewer, including the bounded revision loop.
- **Single-agent baseline:** one structured LLM call creates notes and the same quiz counts from the same passage.
- Each topic produced **7 items per method** (5 MCQs + 2 short answers): **35 items per method, 70 reviewed items total**.
- The source-grounded, blinded rubric was completed by an **AI coding assistant**, not an independent human. A second human reviewer could judge borderline overlap differently.

| Method | Usable items | Rate | Wrong key | Unsupported | Ambiguous | Duplicate | Mean runtime | Mean tokens | Mean calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Multi-agent + Reviewer** | 31 / 35 | 88.6% | 0 | 0 | 0 | 4 | 11.23 s | 8,600.6 | 4.00 |
| **Single-agent baseline** | 35 / 35 | 100.0% | 0 | 0 | 0 | 0 | 3.69 s | 1,575.0 | 1.00 |

| Topic | Multi-agent usable | Baseline usable |
| --- | ---: | ---: |
| Self-attention | 7 / 7 | 7 / 7 |
| Gradient descent | 7 / 7 | 7 / 7 |
| B+ tree indexes | 7 / 7 | 7 / 7 |
| CPU scheduling | 6 / 7 | 7 / 7 |
| TCP reliability | 4 / 7 | 7 / 7 |

**What the result means:** this is an honest negative result for the multi-agent design on this task. Both methods produced correct, supported, unambiguous items, but the Reviewer missed four semantically duplicated questions—one in CPU scheduling and three in TCP reliability. The multi-agent run made four times as many LLM calls, used about 5.5 times the tokens, and took about three times as long without improving usability. Runtime is wall-clock time around a complete treatment; tokens are provider-reported usage summed across every API attempt. Cost is not reported because no stable price table is stored.

This is one run per topic on five short passages: a descriptive case study, not a statistically strong benchmark. The completed [evaluation report](evaluation/results.md), fixed [topics](evaluation/topics.json), [rubric](evaluation/rubric.csv), and [runner](evaluation/run_evaluation.py) are included for transparency. Generated raw model responses, pilot runs, logs, review sheets, and hidden mappings are local working artifacts and are intentionally not published.

## What I learned

- **More agents do not automatically mean better output.** The multi-agent workflow was easier to inspect and gave richer explanations, but the single-call baseline was faster, cheaper, and slightly better on this narrowly scored quiz task. Measuring against a simpler baseline changed the conclusion.
- **LLM reviewers are not reliable duplicate detectors.** The Reviewer caught schema and correctness issues yet passed four questions that repeated facts already tested elsewhere. Keyword or embedding overlap checks are concrete next steps; another agent alone is unlikely to solve semantic redundancy.
- **Orchestration belongs in ordinary code.** Deterministic Python enforces item counts, response schemas, citation validity, the call budget, retry limits, and the single revision round. A graph framework would be reasonable if the workflow later needs durable branching, parallelism, or human approval checkpoints; this version did not need that complexity.
- **Grounding needs an honest escape hatch.** Lexical TF-IDF can return weak candidates when the source does not cover a planned step. The workflow should allow the Researcher to report missing evidence instead of forcing a citation. Citation validation also had to accept any excerpt genuinely supplied in that request while still rejecting fabricated chunk IDs.
- **Small architecture choices compound.** A shared, serializable session state made it possible to stream progress to Streamlit, grade later, export results, create browser-only demo history, and test most behavior without a real API.
- **Evaluation is more useful than a demo alone.** The project tests the real path with DeepSeek, keeps an offline deterministic mode for CI, and publishes the unfavorable result as well as the polished UI. The most useful lesson is to treat the four duplicates as a product requirement, not hide them behind a success claim.

## Limitations and next steps

| Current limitation | Next improvement |
| --- | --- |
| LLM review missed semantic duplicates. | Add lexical/embedding redundancy checks before accepting an item, then repeat the blinded evaluation. |
| TF-IDF is lexical rather than semantic. | Compare hybrid or embedding retrieval on passages with paraphrased evidence. |
| Topic-only notes are unsourced. | Keep the visible model-generated warning and consider optional web search with traceable citations later. |
| Evaluation is small and AI-graded. | Add an independent human second pass and more topics/profile samples. |
| JSON memory is local and intentionally simple. | Add spaced-repetition scheduling or a database only when persistence requirements justify it. |

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Current result: **82 passed**. Tests use the deterministic fake client for most cases and cover the Researcher evidence edge cases, Reviewer revision bounds, answer grading, atomic memory, evaluation math, document extraction, and UI mode visibility. A live DeepSeek smoke run was also completed on the bundled sample.

<details>
<summary><strong>Deploy Demo Mode to Streamlit Community Cloud</strong></summary>

1. Create a Streamlit Community Cloud app from this repository, branch `main`, entry point `app.py`.
2. In **App settings → Secrets**, add:

   ```toml
   LLM_BASE_URL = "https://api.deepseek.com"
   LLM_MODEL = "deepseek-chat"
   LLM_API_KEY = "your-deepseek-api-key"
   LLM_TIMEOUT_SECONDS = "120"
   LLM_TEMPERATURE = "0.2"
   LLM_FAKE_MODE = "false"
   DEMO_MODE = "true"
   ```

3. Deploy, then verify in a fresh/private browser: the fixed sample works, the uploader is absent, visitor history is browser-session only, the third run completes, and the fourth is blocked with a clear limit message.
4. Put the tested URL in this README before calling it a live demo. Never add the real key to GitHub or a tracked `secrets.toml`.

Demo Mode allows three runs per browser session and writes no visitor history. Normal local mode keeps up to ten compact summaries in ignored `memory.json` using atomic file replacement. `STUDY_MEMORY_PATH` can point local development at another JSON file. On Streamlit Community Cloud the filesystem is temporary, so personal study history should remain local or move to durable storage later.

</details>

## Project layout

```text
studykit-agents/
├── app.py                         # Streamlit interface and upload workflow
├── sample_data/
│   └── sample_notes.md            # Bundled B+ tree / query-performance guide
├── src/
│   ├── agents.py                  # Planner, Researcher, Quiz, Reviewer, grading
│   ├── workflow.py                # Ordering, budgets, validation, bounded revision
│   ├── tools.py                   # PDF/Markdown/TXT loading and TF-IDF retrieval
│   ├── state.py                   # Shared StudySession model
│   ├── llm.py                     # DeepSeek-compatible JSON client and retries
│   ├── memory.py                  # Atomic local summaries and weak areas
│   ├── config.py                  # Environment and Streamlit secret precedence
│   ├── fake_responses.py          # Deterministic offline responses
│   └── __main__.py                # Small command-line fake walkthrough
├── evaluation/
│   ├── run_evaluation.py          # Multi-agent vs baseline experiment/report code
│   ├── topics.json                # Five fixed evaluation passages
│   ├── rubric.csv                 # Completed source-grounded review rubric
│   ├── results.json               # Machine-readable aggregate results
│   └── results.md                 # Human-readable evaluation report
├── docs/
│   └── screenshots/app-home.jpg   # README preview of the running UI
├── tests/                         # 82 automated tests
├── .env.example                   # Public placeholders only
├── .gitignore                     # Secrets, caches, plans, memory, raw eval artifacts
├── .streamlit/config.toml         # Teal theme and 2 MB upload limit
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Privacy and repository hygiene

- The real `.env` and `.streamlit/secrets.toml` are ignored; only `.env.example` placeholders are published.
- `memory.json` is personal local history and is ignored.
- Planning documents, Word documents, Python caches, virtual environments, logs, generated raw LLM outputs, blinded review worksheets, and answer-key mappings are not part of the public repository.
- Uploaded study files are handled in session state for the run; only compact topic/score/weak-area summaries are written to local memory.
- When using the live provider, relevant prompts and document excerpts are sent to DeepSeek under your API account. Do not upload material you are not allowed to share with that provider.

<div align="center">

**Built as a small, evaluated multi-agent AI-engineering project: visible agents, explicit bounds, honest results, and a UI that makes the process easy to inspect.**

</div>

