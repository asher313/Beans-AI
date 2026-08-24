"""The Beans backend (Ch. 16 §16.4, Ch. 17).

POST /chat            — streams SSE events: message (deltas), tool_start /
                        tool_end, manifest, approval_required, done.
GET  /approvals       — pending refund approvals (the staff queue).
POST /approvals/{id}  — resume a paused run with an approve/reject decision;
                        only this path sets the registry's approved flag.
GET  /health

Requires the docker-compose stack (Postgres for the checkpointer). Unit tests
never touch this file's runtime — they test the graph with fakes.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import queue
import threading
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from .config import settings
from .db.session import db_session
from .graph.beans import build_beans_graph
from .graph.deps import make_context_builder
from .llm.client import LLM, make_tracer
from .tools.registry import ToolRegistry, make_db_recorder
from .tools.sunrise import register_sunrise_tools

app = FastAPI(title="Beans — Sunrise Coffee Roasters")
# Wide-open CORS is for LOCAL DEVELOPMENT ONLY. In production, pin
# allow_origins to the frontend's real origin (Ch. 14: least privilege).
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_exit_stack = contextlib.ExitStack()
_graph = None
# Pending HITL interrupts, keyed by thread (session) id. The durable copy
# lives in the Postgres checkpointer; this is the fast lookup for the queue.
PENDING_APPROVALS: dict[str, dict] = {}


@app.on_event("startup")
def startup() -> None:
    global _graph
    tracer = make_tracer()
    llm = LLM(tracer)
    registry = register_sunrise_tools(
        ToolRegistry(tracer=tracer, recorder=make_db_recorder(db_session))
    )
    build_ctx = make_context_builder(db_session, llm=llm, tracer=tracer, registry=registry)

    # PostgresSaver makes every pause and crash survivable (Ch. 6).
    from langgraph.checkpoint.postgres import PostgresSaver

    saver = _exit_stack.enter_context(PostgresSaver.from_conn_string(settings.database_url))
    saver.setup()
    _graph = build_beans_graph(llm, registry, build_ctx, checkpointer=saver)


@app.on_event("shutdown")
def shutdown() -> None:
    _exit_stack.close()


class ChatRequest(BaseModel):
    message: str
    user_id: str = "user-priya"       # demo default; real deployments authenticate
    session_id: str | None = None


class ApprovalDecision(BaseModel):
    approved: bool
    approved_by: str | None = None


def _chunk_text(text: str, size: int = 48):
    for i in range(0, len(text), size):
        yield text[i: i + size]


def _events_from_update(update: dict[str, Any], thread_id: str):
    """Translate one graph update into frontend events (Ch. 5 §5.5's schema)."""
    for node, payload in update.items():
        if node == "__interrupt__":
            for intr in payload:
                info = dict(intr.value) if isinstance(intr.value, dict) else {"value": intr.value}
                info["thread_id"] = thread_id
                PENDING_APPROVALS[thread_id] = info
                yield {"event": "approval_required", "data": json.dumps(info)}
            continue
        if not isinstance(payload, dict):
            continue
        for m in payload.get("messages", []) or []:
            if m.get("role") == "tool":
                # Node updates arrive after execution, so start/end pair up here;
                # the status line UX still works (see comment in repo README).
                yield {"event": "tool_start", "data": json.dumps({"tool": m.get("tool")})}
                yield {"event": "tool_end",
                       "data": json.dumps({"tool": m.get("tool"), "result": m.get("content", "")[:500]})}
            elif m.get("role") == "assistant":
                if m.get("manifest"):
                    yield {"event": "manifest", "data": json.dumps(m["manifest"])}
                for delta in _chunk_text(m.get("content", "")):
                    yield {"event": "message", "data": json.dumps({"delta": delta})}


@app.post("/chat")
async def chat(req: ChatRequest):
    if _graph is None:
        raise HTTPException(503, "graph not ready")
    thread_id = req.session_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    state = {
        "messages": [{"role": "user", "content": req.message}],
        "user_id": req.user_id, "session_id": thread_id,
        "steps": 0, "done": False, "pending_refund": None,
    }

    q: queue.Queue = queue.Queue()

    def worker() -> None:
        try:
            for update in _graph.stream(state, config, stream_mode="updates"):
                q.put(("update", update))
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
def list_approvals() -> list[dict]:
    return [{"thread_id": tid, **info} for tid, info in PENDING_APPROVALS.items()]


@app.post("/approvals/{thread_id}")
def resolve_approval(thread_id: str, decision: ApprovalDecision) -> dict:
    """The HITL resume path — the ONLY code that sets approved=True (Ch. 9 check 3)."""
    if _graph is None:
        raise HTTPException(503, "graph not ready")
    from langgraph.types import Command

    config = {"configurable": {"thread_id": thread_id}}
    result = _graph.invoke(
        Command(resume={"approved": decision.approved, "approved_by": decision.approved_by}),
        config,
    )
    PENDING_APPROVALS.pop(thread_id, None)
    final = next((m["content"] for m in reversed(result.get("messages", []))
                  if m.get("role") == "assistant"), "")
    return {"thread_id": thread_id, "approved": decision.approved, "message": final}


@app.get("/health")
def health() -> dict:
    return {"ok": True, "graph_ready": _graph is not None}
