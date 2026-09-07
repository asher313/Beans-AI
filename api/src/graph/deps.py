"""Production wiring for the graph's context builder.

The pure builder (context/build.py) takes plain data; this module is the thin
impure shell that gathers that data — versioned prompt from the prompts table,
retrieval for knowledge-bearing nodes, memory facts SCOPED IN SQL, history
from state, and the current run's native tool transcript — and hands it over.
Tests stub this whole layer with a two-line function.
"""
from __future__ import annotations

import uuid

from ..context.build import (
    ContextState, MemoryFact, PromptRecord, RetrievedChunk, ToolResultEntry, Turn,
    build_context, load_prompt,
)
from ..llm.client import ROUTES
from ..rag.embed import embed_text
from ..rag.retrieve import retrieve

KNOWLEDGE_NODES = {"product"}  # nodes whose context includes retrieved documents

# Which model route each node calls — its max_tokens is the output reserve
# the builder must hold back (Ch. 10 §16.6: the budget is an invariant).
NODE_ROUTES = {"classify": "classify"}   # every other node: the answer route

# Fallback prompts if the prompts table is unreachable (dev convenience only;
# production loads versioned prompts from the table — Ch. 16 §16.3).
FALLBACK_PROMPTS = {
    "classify": ("Classify the customer's latest message for Sunrise Coffee Roasters. "
                 'Reply as JSON: {"label": "product_question" | "order_issue" | '
                 '"subscription_change" | "other"}. No prose.'),
    "product": ("You are Beans, the assistant for Sunrise Coffee Roasters. Answer ONLY from "
                "the retrieved documents, citing sources like [shipping-policy.md]. If the "
                "documents don't contain the answer, say so and offer to connect the team. "
                "Never discuss anything but Sunrise Coffee."),
    "orders": ("You are Beans, helping a Sunrise Coffee customer with an order. Use the "
               "available tools to look up real data; never guess order details. Refunds "
               "require policy justification and human approval."),
    "subscription": ("You are Beans, managing a Sunrise Coffee subscription. Confirm what "
                     "you changed. Pausing is reversible; say so."),
    "escalate": "Summarize the request briefly for the staff team.",
}


def native_transcript(messages: list[dict]) -> list[dict]:
    """Rebuild the CURRENT run's provider transcript from state: for each
    assistant message that carries native content blocks, the tool_result
    messages that answer its tool_use blocks, paired by tool_use_id. An
    assistant message whose tool_use blocks are not all answered is skipped
    (its text still reaches history), so a dangling pair can never be sent
    (Ch. 15 §15.13)."""
    # Only messages after the latest user turn belong to the current run.
    start = 0
    for i, m in enumerate(messages):
        if m.get("role") == "user":
            start = i + 1
    run = messages[start:]
    results_by_id = {m.get("tool_use_id"): m for m in run
                     if m.get("role") == "tool" and m.get("tool_use_id")}
    transcript: list[dict] = []
    for m in run:
        blocks = m.get("blocks") if m.get("role") == "assistant" else None
        if not blocks:
            continue
        tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
        if not tool_uses or not all(b.get("id") in results_by_id for b in tool_uses):
            continue
        transcript.append({"role": "assistant", "content": blocks})
        transcript.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": b["id"],
             "content": str(results_by_id[b["id"]].get("content", ""))}
            for b in tool_uses
        ]})
    return transcript


def make_context_builder(session_factory, llm=None, tracer=None, registry=None, budget: int = 8000):
    """Returns build_ctx(node, state) -> (messages, manifest) for the graph."""

    def build_ctx(node: str, state: dict):
        # Prompt: versioned, from the prompts table (fallback for dev).
        try:
            with session_factory() as s:
                prompt = load_prompt(s, node)
        except Exception:
            prompt = PromptRecord(name=node, version=0,
                                  text=FALLBACK_PROMPTS.get(node, FALLBACK_PROMPTS["orders"]))

        # History: everything but the latest user message, mapped to turns.
        # Assistant messages that were pure tool requests (no text) are not
        # conversation; they live in the native transcript instead.
        msgs = state.get("messages", [])
        request = ""
        for m in reversed(msgs):
            if m.get("role") == "user":
                request = m.get("content", "")
                break
        history = [Turn(role=m["role"], content=str(m.get("content", "")))
                   for m in msgs
                   if m.get("role") == "user"
                   or (m.get("role") == "assistant" and str(m.get("content", "")).strip())][:-1]

        # Tool results: native pairs for this run; legacy flattened entries
        # only for results that carry no tool_use_id.
        transcript = native_transcript(msgs)
        tool_results = [
            ToolResultEntry(tool=m.get("tool", "?"), result=str(m.get("content", "")), age_rank=i)
            for i, m in enumerate(reversed([m for m in msgs
                                            if m.get("role") == "tool" and not m.get("tool_use_id")]))
        ]

        # Retrieval, for knowledge-bearing nodes only — ACL from the user's
        # rights, filtered inside the retriever's SQL (Ch. 8 §8.5).
        chunks: list[RetrievedChunk] = []
        if node in KNOWLEDGE_NODES and request:
            try:
                with session_factory() as s:
                    hits = retrieve(request, session=s, embed=embed_text,
                                    permitted_acl=("public",), llm=llm, tracer=tracer,
                                    history=[{"role": t.role, "content": t.content} for t in history])
                chunks = [RetrievedChunk(id=str(c.id), source=c.source, section=c.section,
                                         score=c.fused_score, text=c.text) for c in hits]
            except Exception:
                chunks = []  # retrieval down -> the node abstains in code, never improvises

        # Memory facts (max 5, unsuperseded), scoped to THIS customer in SQL
        # before any LIMIT (Ch. 16 §16.6). Demo identities are not UUIDs and
        # therefore own no memories — an honest empty list, not a guess.
        facts: list[MemoryFact] = []
        try:
            user_uuid = uuid.UUID(str(state.get("user_id", "")))
        except ValueError:
            user_uuid = None
        if user_uuid is not None:
            try:
                from sqlalchemy import select

                from ..db.models import Memory
                with session_factory() as s:
                    rows = s.execute(
                        select(Memory)
                        .where(Memory.user_id == user_uuid, Memory.superseded_by.is_(None))
                        .order_by(Memory.created_at.desc())
                        .limit(10)
                    ).scalars().all()
                    facts = [MemoryFact(id=str(r.id), fact=r.fact) for r in rows]
            except Exception:
                facts = []

        # Tool definitions, scoped per node by the registry (the builder scopes
        # again — belt and suspenders; the product node ends up with none).
        tool_defs = registry.schemas(node=node) if registry is not None else []

        route = NODE_ROUTES.get(node, "answer")
        ctx_state = ContextState(prompt=prompt, tool_defs=tool_defs,
                                 chunks=chunks, memory_facts=facts, history=history,
                                 tool_results=tool_results, native_transcript=transcript)
        return build_context(node, request, ctx_state, budget=budget,
                             output_reserve=ROUTES[route]["max_tokens"])

    return build_ctx
