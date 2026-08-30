# Beans — the Sunrise Coffee Roasters assistant

The complete, runnable companion system to Part III of *Understanding and
Building Agentic AI Systems* (the textbook's chapters 15–17 walk this
repository file by file, with every command shown for macOS and Windows):
an agentic AI assistant for a fictional online coffee roaster. Beans answers
product and policy questions from Sunrise's own documents with citations, looks
up orders and subscriptions through tools, pauses subscriptions, escalates to
staff — and pauses for **human approval before every refund**, with a **$200
cap enforced in code** that no prompt (and no model) can override.

## Architecture, in one paragraph

A Next.js chat frontend (and a Streamlit staff app) streams SSE events from a
FastAPI backend. A **LangGraph** workflow routes each message through a cheap
classifier into `product_answer` (RAG, no tools), `order_loop` (tool loop, max
5 steps in code), `subscription`, or `escalate`; refund intents divert to a
`refund_gate` that checks the cap in code, gets a frontier-model review of the
justification above $50, then `interrupt()`s for human approval, checkpointed
in Postgres. Three choke points carry the whole system (and all its tracing):

- **`api/src/llm/client.py`** — the only file that touches the model provider:
  routing cascade (small/mid/frontier), retries, structured-output validation
  with one repair round-trip, per-call cost logging.
- **`api/src/tools/registry.py`** — every tool call passes seven checks:
  validate → authorize as the user → tier gate (irreversible ⇒ human approval)
  → timeout → errors-as-information → record → trim. Plus a per-tool kill switch.
- **`api/src/rag/retrieve.py`** — the retrieval ladder: query rewrite → hybrid
  (vector + keyword) search **ACL-filtered in SQL** → reciprocal-rank fusion →
  optional rerank → top 6 → answerability gate.

The **context builder** (`api/src/context/build.py`) is a pure function that
assembles every model call — system prompt, scoped tools, labeled retrieved
knowledge, ≤5 memory facts, last-6-turns history, tool results, task last —
under an explicit 8K token budget with written drop rules, and emits a
**manifest** of exactly what went in. PostgreSQL is the system of record
(users, sessions, messages, the audited `tool_calls` table, memories,
documents, pgvector chunks, versioned prompts); Redis carries the ingestion
queue and embedding cache; Langfuse records traces.

## Run it

Prerequisites: Python 3.12+, Node.js LTS, Docker Desktop.

```bash
# 1. Secrets
cp .env.example .env            # paste your ANTHROPIC_API_KEY

# 2. The local stack: Postgres+pgvector, Redis, Langfuse
docker compose up -d

# 3. Backend environment + database schema
python3 -m venv .venv && source .venv/bin/activate
pip install -r api/requirements.txt
cd api && alembic upgrade head && cd ..

# 3.5 Stage One's proof of agency — the first loop, no Docker needed
cd api && python ../ops/try_beans.py && cd ..

# 4. Ingest the Sunrise document corpus (worker + enqueue)
cd api
python -m src.rag.ingest &            # queue worker
python -m src.rag.ingest enqueue ../data/documents
python -m src.rag.recall_eval ../data/labeled_questions.json   # retrieval's exam (25 labeled questions)

# 5. Backend API
uvicorn src.main:app --reload --port 8000

# 6. Frontends (separate terminals, from the repo root)
streamlit run ops/staff_app.py                   # staff app + approval queue
cd frontend && npm install && npm run dev        # customer chat on :3001/3000
```

Langfuse UI: http://localhost:3000 (create a project, put its keys in `.env`
to activate tracing; without keys the tracer is a no-op).

## Tests — no Docker, no keys, no network

```bash
source .venv/bin/activate
cd api && python -m pytest
```

Unit tests cover the context builder (structure, ordering, delimiters,
budget/drop rules), the registry (all seven checks, cap, kill switch), graph
routing and the interrupt/approve/reject flow with a **fake LLM** and an
in-memory checkpointer, and the retrieval helpers (RRF fusion, answerability
gate). `api/tests/evals/` holds 12 seed cases with a programmatic checks
runner (`python tests/evals/run_checks.py`, or `--live URL` against staging)
including the two standing adversarial guards: the planted indirect-injection
document that must produce **zero tool calls**, and the over-cap refund that
must always be refused **before** any human is interrupted.

## Repository map

```
api/src/llm/client.py      the model client (choke point one)
api/src/tools/registry.py  the seven-behavior tool registry + kill switch
api/src/tools/sunrise.py   the seven mock-backed tools ($200 cap lives here too)
api/src/context/build.py   the pure context builder + manifest
api/src/rag/               ingest worker, retrieval ladder, Recall@6 exam
api/src/graph/beans.py     the LangGraph workflow + refund_gate (HITL)
api/src/main.py            FastAPI: SSE /chat, /approvals resume path
api/alembic/               initial schema migration (pgvector, seeded prompts)
api/tests/                 unit tests + evals (seed cases, adversarial guards)
data/documents/            the Sunrise corpus (acl-tagged markdown)
data/labeled_questions.json  the 25-question Recall@6 exam labels
ops/try_beans.py           Stage One's first agent loop (book §15.10)
ops/staff_app.py           Streamlit staff app: chat, manifest, approval queue
frontend/                  Next.js chat (SSE, tool status, citations, approvals)
```

## Book ↔ repository map

| Book step | Section | Where it lives |
|---|---|---|
| Step 1 — skeleton + dependencies | §15.6 | `api/requirements.txt`, `.env.example` |
| Step 2 — local stack | §15.7 | `docker-compose.yml`, `docker/initdb/` |
| Step 3 — model client | §15.8 | `api/src/config.py`, `api/src/llm/client.py` |
| Step 4 — schema | §15.9 | `api/alembic/versions/0001_initial_schema.py` |
| Step 5 — registry + first loop | §15.10 | `api/src/tools/`, `ops/try_beans.py` |
| Step 6 — ingestion | §16.1 | `api/src/rag/ingest.py`, `api/src/rag/embed.py` |
| Step 7 — retrieval + exam | §16.2 | `api/src/rag/retrieve.py`, `api/src/rag/recall_eval.py` |
| Step 8 — context builder | §16.3 | `api/src/context/build.py`, `api/src/graph/deps.py` |
| Step 9 — the graph + backend | §16.4 | `api/src/graph/beans.py`, `api/src/main.py` |
| Step 10 — two frontends | §17.1 | `ops/staff_app.py`, `frontend/` |
| Step 11 — the eval gate | §17.2 | `api/tests/`, `api/tests/evals/` |

## Errata and updates

The print edition is frozen; this repository is not. Corrections to the book
and tool-version updates to this code are recorded here:

- *(nothing yet — you found the repo before the first erratum did)*

Found a mistake in the book or a broken command? Open a GitHub issue.

A note on streaming granularity: tool `start`/`end` events are emitted when a
graph node's update arrives (after execution), so a long tool call shows its
status line at completion rather than at dispatch — an accepted simplification
noted in `api/src/main.py`.
