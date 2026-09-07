# Beans — the Sunrise Coffee Roasters assistant

The complete, runnable companion system to Part III of *Understanding and
Building Agentic AI Systems* (the textbook's chapters 15–17 walk this
repository file by file, with every command shown for macOS and Windows):
an agentic AI assistant for a fictional online coffee roaster. Beans answers
product and policy questions from Sunrise's own documents with citations, looks
up orders and subscriptions through tools, pauses subscriptions, escalates to
staff — and pauses for **human approval before every refund**, with a **$200
cap enforced in code** that no prompt (and no model) can override.

**This is a local teaching demo, not a deployable service.** Its boundaries
are stated in the book (§14.6, §16.6, §16.7, §17.5) and below. Keep it on
loopback with synthetic data.

## Which revision matches the book

| Tag | What it is |
|---|---|
| `v1.1-print` | The repository state the print edition describes (Appendix D records its commit). Includes every correction from the September 2026 technical review. **Clone this.** |
| `v1.0-print` | The state the technical review examined; kept for reference. |

## Architecture, in one paragraph

A Next.js chat frontend (and a Streamlit staff app) streams SSE events from a
FastAPI backend. A **LangGraph** workflow routes each message through a cheap
classifier into `product_answer` (RAG, no tools, abstains in code when there is
no evidence), `order_loop` (tool loop, max 5 steps in code), `subscription`, or
`escalate`; refund intents divert to `refund_review` (the $200 cap in code,
then — above $50 — a frontier-model review grounded in the real order record
and the refund policy, in its own checkpointed node) and then `refund_gate`,
which `interrupt()`s for human approval, checkpointed in Postgres. Three choke
points carry the whole system (and all its tracing):

- **`api/src/llm/client.py`** — the only file that touches the model provider:
  routing cascade (small/mid/frontier), retries, structured-output validation
  with one repair round-trip, per-call cost logging, and the **native tool
  transcript** (assistant content blocks + `tool_result` pairs) passed through
  untouched.
- **`api/src/tools/registry.py`** — every tool call passes seven checks:
  validate → authorize as the user → tier gate (irreversible ⇒ human approval)
  → timeout → errors-as-information → record → trim. Plus a per-tool kill switch
  and an **execution-time allowlist**: `execute(..., node=...)` refuses any tool
  outside that workflow step's list, whatever the model asked for.
- **`api/src/rag/retrieve.py`** — the retrieval ladder: query rewrite → hybrid
  (vector + PostgreSQL full-text) search **ACL-filtered in SQL** →
  reciprocal-rank fusion → optional rerank hook → top 6 → a two-bar
  answerability gate (vector and lexical evidence judged separately).

The **context builder** (`api/src/context/build.py`) is a pure function that
assembles every model call — system prompt, scoped tools, labeled retrieved
knowledge, ≤5 memory facts (scoped to the customer in SQL), last-6-turns
history, the task last, then the current run's native tool pairs in protocol
order — under an explicit token budget that is an **invariant**: it counts tool
schemas, holds back the route's real output allowance, and raises
`ContextBudgetError` instead of pretending the limit held. It emits a
**manifest** of exactly what went in. PostgreSQL is the system of record
(users, sessions, messages, the audited `tool_calls` table, memories,
documents, pgvector chunks, versioned prompts, and the durable `approvals`
queue); Redis carries the ingestion queue and an embedding cache keyed by
**embedding space**; Langfuse records traces when keys are set.

## Run it (the consolidated route — book §15.12 and §17.5)

Prerequisites: Python 3.12, Node.js LTS, Docker Desktop. Work in a fresh folder.

```bash
# Step A — the same source as the book
git clone https://github.com/asher313/Beans-AI.git
cd Beans-AI
git checkout --detach v1.1-print

# Step B — environment (macOS: python3 / source .venv/bin/activate;
#          Windows: py -3.12 / .\.venv\Scripts\python.exe if activation is blocked)
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r api/requirements.lock      # the tested set
python -m pip check

# Step C — secrets at the REPOSITORY ROOT (found by absolute path from api/)
cp .env.example .env            # paste ANTHROPIC_API_KEY; OPENAI_API_KEY before semantic ingestion

# Step F — core services, migrations, tests, the first loop
docker compose up -d db redis                        # ports bound to 127.0.0.1
docker compose exec db pg_isready -U beans -d beans
cd api
python -m alembic upgrade head                       # schema + approvals table
python -m pytest                                     # 73 tests, no keys, no Docker needed
python ../ops/try_beans.py                           # live model, mock tools

# Knowledge — worker + enqueue (separate terminals, both from api/)
python -m src.rag.ingest                             # worker; prints its embedding space
python -m src.rag.ingest enqueue ../data/documents
python -m src.rag.ingest rebuild ../data/documents   # after changing embedding mode
python -m src.rag.recall_eval ../data/labeled_questions.json          # dev set
python -m src.rag.recall_eval ../data/labeled_questions_heldout.json  # held-out

# Backend + frontends
python -m uvicorn src.main:app --host 127.0.0.1 --port 8000
python -m streamlit run ../ops/staff_app.py --server.address 127.0.0.1   # from the root: ops/staff_app.py
cd ../frontend && cp .env.local.example .env.local && npm install && npm run dev  # 127.0.0.1:3001
```

Langfuse (optional, historical v2 teaching stack): `docker compose up -d langfuse`,
open http://localhost:3000, create a project, put its keys in `.env`. Without
keys the tracer is a no-op and `/health` says so.

## Tests — no Docker, no keys, no network

```bash
cd api && python -m pytest                    # 73 unit + adversarial tests
python tests/evals/run_checks.py              # offline gate (structure + adversarial subset)
python tests/evals/run_checks.py --live http://localhost:8000   # replay against a running Beans
```

Unit tests cover the context builder (structure, ordering, delimiters,
budget/drop rules, the budget invariant, the native pair order), the registry
(all seven checks, cap, kill switch, execution-time allowlist, remaining-balance
and idempotent refunds), graph routing and the review → interrupt → approve /
reject flow with a **fake LLM** and an in-memory checkpointer (including the
abstention branch, the oversized-request reply, and the per-run tool-call cap),
the provider adapter's exact outgoing request (`test_client_protocol.py`),
ingestion fingerprints and cache keys, and the retrieval helpers.
`api/tests/evals/` holds 12 seed cases with a checks runner: offline it
validates every case (rejecting check names it cannot enforce) and runs the two
standing adversarial guards — the planted indirect-injection document that must
produce **zero** executed tool calls, and the over-cap refund refused **before**
any human is interrupted; live it reads executed actions from the `tool_calls`
ledger, not the stream, and skips the planted case unless you ingested
`tests/evals/fixtures` and pass `--planted`. CI (`.github/workflows/ci.yml`)
runs the locked install, pytest, and the offline gate.

## What is still NOT production (book §17.5 release gates)

- The request's `user_id` is client-controlled — no customer authentication.
- The staff token is a shared secret, not verified staff identity.
- Orders and the refund ledger are in-memory fixtures; no payment sandbox.
- The ingestion worker pops jobs destructively (no acknowledgement / DLQ).
- No total wall-clock deadline or cross-run dollar budget; no deletion workflow.
- Tracing is optional and does not build a full trace tree; no judged evaluation.
- The Dockerfile and lock exist; hosting configuration, backups, and rollback do not.

## Repository map

```
api/src/config.py          settings; .env resolved by ABSOLUTE path (repo root)
api/src/llm/client.py      the model client (choke point one) + native transcript
api/src/tools/registry.py  the seven-check registry, kill switch, node allowlist
api/src/tools/sunrise.py   the seven mock-backed tools ($200 cap, balance, idempotency)
api/src/context/build.py   the pure context builder + budget invariant + manifest
api/src/rag/embed.py       embeddings, tagged with their embedding space
api/src/rag/ingest.py      worker; fingerprint = body+acl+title+chunker+space; rebuild
api/src/rag/retrieve.py    the retrieval ladder + two-bar answerability gate
api/src/rag/recall_eval.py Hit Rate@6 + gate false-acceptance exam
api/src/graph/beans.py     the LangGraph workflow: budgets, refund_review, refund_gate
api/src/graph/deps.py      production wiring: prompts, retrieval, memory (SQL-scoped)
api/src/main.py            FastAPI: SSE /chat, durable /approvals, ledger, /health
api/alembic/               0001 schema (pgvector, seeded prompts), 0002 approvals
api/Dockerfile             API/worker image (slim, non-root, health check)
api/requirements.lock      the tested dependency set (CI installs it)
api/tests/                 unit tests + evals (seed cases, adversarial guards, runner)
data/documents/            the Sunrise corpus (acl-tagged markdown)
data/labeled_questions*.json  dev (25 answerable + 5 unanswerable) and held-out labels
ops/try_beans.py           Stage One's first agent loop (book §15.10)
ops/staff_app.py           Streamlit staff app: chat, manifest, approval queue
frontend/                  Next.js chat (SSE, tool status, citations, approvals)
.github/workflows/ci.yml   locked install + pytest + offline gate
```

## Book ↔ repository map

| Book step | Section | Where it lives |
|---|---|---|
| Step 1 — skeleton + dependencies | §15.6 | `api/requirements.txt`, `api/requirements.lock`, `.env.example` |
| Step 2 — local stack | §15.7 | `docker-compose.yml`, `docker/initdb/` |
| Step 3 — model client + settings | §15.8, §15.12 | `api/src/config.py`, `api/src/llm/client.py` |
| Step 4 — schema | §15.9 | `api/alembic/versions/0001_initial_schema.py` |
| Step 5 — registry + first loop | §15.10, §15.13 | `api/src/tools/`, `ops/try_beans.py`, `api/tests/test_client_protocol.py` |
| Step 6 — ingestion | §16.1, §16.6 | `api/src/rag/ingest.py`, `api/src/rag/embed.py` |
| Step 7 — retrieval + exam | §16.2 | `api/src/rag/retrieve.py`, `api/src/rag/recall_eval.py` |
| Step 8 — context builder | §16.3, §16.6 | `api/src/context/build.py`, `api/src/graph/deps.py` |
| Step 9 — the graph + backend | §16.4, §16.7 | `api/src/graph/beans.py`, `api/src/main.py`, `0002_approvals.py` |
| Step 10 — two frontends | §17.1 | `ops/staff_app.py`, `frontend/` |
| Step 11 — the eval gate | §17.2 | `api/tests/`, `api/tests/evals/`, `.github/workflows/ci.yml` |
| Step 12 — production gates | §17.3, §17.5 | `api/Dockerfile`, this README's "still NOT production" list |

## Errata and updates

The print edition is frozen; this repository is not. Corrections to the book
and tool-version updates to this code are recorded here:

- **2026-09-07 — v1.1-print.** Applied the September 6, 2026 technical review
  (book Appendix D): absolute-path `.env` loader and Alembic alignment;
  loopback port bindings; embedding-space-tagged cache keys and document
  fingerprints with a versioned `rebuild`; execution-time tool allowlists; the
  budget invariant with the route's real output reserve; an explicit abstention
  branch; per-run tool and cost caps; a durable `approvals` table with an atomic
  decision and a staff token; remaining-balance and idempotency checks in the
  refund handler; the model review moved into its own node and grounded in
  order facts; the native tool transcript preserved end to end with a
  provider-adapter test; a stricter live runner; Dockerfile, lock, and CI.
  Tests: 50 → 73.

Found a mistake in the book or a broken command? Open a GitHub issue.
