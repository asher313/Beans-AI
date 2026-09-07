"""The Beans backend (Ch. 16 §16.4, §16.7, Ch. 17).

POST /chat                       — streams SSE events: message (deltas),
                                   tool_start / tool_end, manifest,
                                   approval_required, done.
GET  /approvals                  — pending refund approvals, read from the
                                   durable approvals table (staff token).
POST /approvals/{thread_id}      — atomically decide ONE pending approval and
                                   resume the paused run (staff token). Only
                                   this path sets the registry's approved flag,
                                   and the approver name comes from the
                                   server's verified staff identity, never
                                   from the request body.
GET  /sessions/{thread_id}/tool-calls — the tool_calls ledger for one run
                                   (staff token): what actually executed.
GET  /health

This is a LOCAL TEACHING DEMO (Ch. 14 §14.6, Ch. 17 §17.5): the request's
user_id is client-controlled, not authentication; the staff token is a shared
secret standing in for verified staff identity; CORS is wide open. Keep it on
loopback with synthetic data. Requires the docker-compose stack (Postgres for
the checkpointer and the approvals table).
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import queue
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import select, update
from sse_starlette.sse import EventSourceResponse

from .config import settings
from .db.models import Approval, ToolCall
from .db.session import db_session
from .graph.beans import build_beans_graph
from .graph.deps import make_context_builder
from .llm.client import LLM, make_tracer
from .tools.registry import ToolRegistry, make_db_recorder
from .tools.sunrise import register_sunrise_tools

app = FastAPI(title="Beans — Sunrise Coffee Roasters")
# Wide-open CORS is for LOCAL DEVELOPMENT ONLY. CORS is browser policy, not
# authentication (Ch. 14 §14.6); in production pin allow_origins to the real
# frontend origin and put every route behind verified identity.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_exit_stack = contextlib.ExitStack()
_graph = None
_tracer = None


@app.on_event("startup")
def startup() -> None:
    global _graph, _tracer
    _tracer = make_tracer()
    llm = LLM(_tracer)
    registry = register_sunrise_tools(
        ToolRegistry(tracer=_tracer, recorder=make_db_recorder(db_session))
    )
    build_ctx = make_context_builder(db_session, llm=llm, tracer=_tracer, registry=registry)

    # PostgresSaver makes every pause and crash survivable (Ch. 6).
    from langgraph.checkpoint.postgres import PostgresSaver

    saver = _exit_stack.enter_context(PostgresSaver.from_conn_string(settings.database_url))
    saver.setup()
    _graph = build_beans_graph(llm, registry, build_ctx, checkpointer=saver)
    print(f"[beans] tracing {'LIVE' if _tracer.live else 'OFF (no Langfuse keys)'}; "
          f"staff token {'configured' if settings.beans_staff_token else 'NOT configured'}",
          flush=True)


@app.on_event("shutdown")
def shutdown() -> None:
    _exit_stack.close()


# -- staff identity (teaching stand-in) -----------------------------------
def require_staff(x_staff_token: str | None = Header(default=None)) -> str:
    """A shared secret is NOT identity; it only stops a customer from approving
    a refund by constructing JSON. Production replaces this with real
    authentication and a staff role check (Ch. 14 §14.6)."""
    if not settings.beans_staff_token:
        raise HTTPException(503, "BEANS_STAFF_TOKEN is not configured; the approval path is closed.")
    if x_staff_token != settings.beans_staff_token:
        raise HTTPException(403, "staff token required")
    return settings.beans_staff_name


class ChatRequest(BaseModel):
    message: str
    user_id: str = "user-priya"       # demo default; real deployments authenticate
    session_id: str | None = None


class ApprovalDecision(BaseModel):
    approved: bool
    # approved_by is deliberately NOT accepted from the client.


def _chunk_text(text: str, size: int = 48):
    # Presentation streaming: the completed answer split into deltas — not
    # live model-token streaming (Ch. 5 §5.5).
    for i in range(0, len(text), size):
        yield text[i: i + size]


def _record_pending_approval(info: dict) -> str:
    """Durable copy of the interrupt (Ch. 16 §16.7). Returns the approval id."""
    with db_session() as s:
        row = s.execute(select(Approval).where(Approval.thread_id == info["thread_id"])).scalar_one_or_none()
        if row is None:
            row = Approval(thread_id=info["thread_id"], user_id=str(info.get("user_id", "")),
                           order_id=info.get("order_id"), amount_usd=float(info.get("amount_usd", 0)),
                           reason=str(info.get("reason", "")), review=info.get("review"),
                           status="pending")
            s.add(row)
            s.flush()
        return str(row.id)


def _events_from_update(update_: dict[str, Any], thread_id: str):
    """Translate one graph update into frontend events (Ch. 5 §5.5's schema).
    Node updates arrive after the node ran, so tool start/end pair up here —
    an accepted teaching simplification, not real-time activity."""
    for node, payload in update_.items():
        if node == "__interrupt__":
            for intr in payload:
                info = dict(intr.value) if isinstance(intr.value, dict) else {"value": intr.value}
                info["thread_id"] = thread_id
                info["approval_id"] = _record_pending_approval(info)
                yield {"event": "approval_required", "data": json.dumps(info, default=str)}
            continue
        if not isinstance(payload, dict):
            continue
        for m in payload.get("messages", []) or []:
            if m.get("role") == "tool":
                yield {"event": "tool_start", "data": json.dumps({"tool": m.get("tool")})}
                yield {"event": "tool_end",
                       "data": json.dumps({"tool": m.get("tool"), "result": m.get("content", "")[:500]})}
            elif m.get("role") == "assistant":
                if m.get("manifest"):
                    yield {"event": "manifest", "data": json.dumps(m["manifest"], default=str)}
                for delta in _chunk_text(m.get("content", "")):
                    yield {"event": "message", "data": json.dumps({"delta": delta})}


@app.post("/chat")
async def chat(req: ChatRequest):
    if _graph is None:
        raise HTTPException(503, "graph not ready")
    if len(req.message) > 20_000:
        raise HTTPException(413, "message too long")   # a size limit before any model call
    thread_id = req.session_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    state = {
        "messages": [{"role": "user", "content": req.message}],
        "user_id": req.user_id, "session_id": thread_id,
        "steps": 0, "tool_calls": 0, "cost_usd": 0.0,
        "done": False, "pending_refund": None, "refund_review": None,
    }

    q: queue.Queue = queue.Queue()

    def worker() -> None:
        try:
            for update_ in _graph.stream(state, config, stream_mode="updates"):
                q.put(("update", update_))
        except Exception as e:  # noqa: BLE001
            q.put(("error", str(e)))
        q.put(("end", None))

    threading.Thread(target=worker, daemon=True).start()

    async def event_gen():
        yield {"event": "session", "data": json.dumps({"session_id": thread_id})}
        while True:
            kind, payload = await asyncio.to_thread(q.get)
            if kind == "end":
                break
            if kind == "error":
                yield {"event": "error", "data": json.dumps({"detail": payload})}
                break
            for evt in _events_from_update(payload, thread_id):
                yield evt
        yield {"event": "done", "data": "{}"}

    return EventSourceResponse(event_gen())


@app.get("/approvals")
def list_approvals(_staff: str = Depends(require_staff)) -> list[dict]:
    """The queue, from the durable table — it survives restarts and second workers."""
    with db_session() as s:
        rows = s.execute(select(Approval).where(Approval.status == "pending")
                         .order_by(Approval.created_at)).scalars().all()
        return [{"approval_id": str(r.id), "thread_id": r.thread_id, "user_id": r.user_id,
                 "order_id": r.order_id, "amount_usd": float(r.amount_usd), "reason": r.reason,
                 "review": r.review, "created_at": r.created_at.isoformat() if r.created_at else None}
                for r in rows]


@app.post("/approvals/{thread_id}")
def resolve_approval(thread_id: str, decision: ApprovalDecision,
                     staff: str = Depends(require_staff)) -> dict:
    """The HITL resume path — the ONLY code that sets approved=True (Ch. 9 check 3).
    The status transition is atomic: a second click finds no pending row and
    gets 409 instead of a second refund (Ch. 16 §16.7)."""
    if _graph is None:
        raise HTTPException(503, "graph not ready")
    from langgraph.types import Command

    with db_session() as s:
        claimed = s.execute(
            update(Approval)
            .where(Approval.thread_id == thread_id, Approval.status == "pending")
            .values(status="approved" if decision.approved else "rejected",
                    approved_by=staff, decided_at=datetime.now(timezone.utc))
            .returning(Approval.id)
        ).scalar_one_or_none()
    if claimed is None:
        raise HTTPException(409, "no pending approval for this run (already decided or unknown)")

    config = {"configurable": {"thread_id": thread_id}}
    result = _graph.invoke(
        Command(resume={"approved": decision.approved, "approved_by": staff,
                        "approval_id": str(claimed)}),
        config,
    )
    final = next((m["content"] for m in reversed(result.get("messages", []))
                  if m.get("role") == "assistant"), "")
    return {"thread_id": thread_id, "approval_id": str(claimed), "approved": decision.approved,
            "approved_by": staff, "message": final}


@app.get("/sessions/{thread_id}/tool-calls")
def session_tool_calls(thread_id: str, _staff: str = Depends(require_staff)) -> list[dict]:
    """The ledger: what actually executed for this run, from the tool_calls
    table — the evidence a test asserts against, not the transcript (Ch. 12 §12.6)."""
    try:
        sid = uuid.UUID(thread_id)
    except ValueError:
        return []
    with db_session() as s:
        rows = s.execute(select(ToolCall).where(ToolCall.session_id == sid)
                         .order_by(ToolCall.created_at)).scalars().all()
        return [{"tool": r.tool, "tier": r.tier, "args": r.args, "result": r.result,
                 "latency_ms": r.latency_ms, "created_at": r.created_at.isoformat() if r.created_at else None}
                for r in rows]


@app.get("/health")
def health() -> dict:
    return {"ok": True, "graph_ready": _graph is not None,
            "tracing_live": bool(_tracer and _tracer.live),
            "staff_token_configured": bool(settings.beans_staff_token)}
