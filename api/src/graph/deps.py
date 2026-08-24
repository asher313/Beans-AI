"""Production wiring for the graph's context builder.

The pure builder (context/build.py) takes plain data; this module is the thin
impure shell that gathers that data — versioned prompt from the prompts table,
retrieval for knowledge-bearing nodes, memory facts, history from state — and
hands it over. Tests stub this whole layer with a two-line function.
"""
from __future__ import annotations

from ..context.build import (
    ContextState, MemoryFact, PromptRecord, RetrievedChunk, ToolResultEntry, Turn,
    build_context, load_prompt,
)
from ..rag.embed import embed_text
from ..rag.retrieve import retrieve

KNOWLEDGE_NODES = {"product"}  # nodes whose context includes retrieved documents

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
        msgs = state.get("messages", [])
        request = ""
        for m in reversed(msgs):
            if m.get("role") == "user":
                request = m.get("content", "")
                break
        history = [Turn(role=m["role"], content=str(m.get("content", "")))
                   for m in msgs if m.get("role") in ("user", "assistant")][:-1]

        # Tool results from this run, freshest last in state -> age_rank 0.
        tool_results = [
            ToolResultEntry(tool=m.get("tool", "?"), result=str(m.get("content", "")), age_rank=i)
            for i, m in enumerate(reversed([m for m in msgs if m.get("role") == "tool"]))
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
                chunks = []  # retrieval down -> the node will decline, not improvise

        # Memory facts (max 5, unsuperseded — enforced again in the builder).
        facts: list[MemoryFact] = []
        try:
            from sqlalchemy import select

            from ..db.models import Memory
            with session_factory() as s:
                rows = s.execute(
                    select(Memory).where(Memory.superseded_by.is_(None)).limit(10)
                ).scalars().all()
                facts = [MemoryFact(id=str(r.id), fact=r.fact) for r in rows
                         if str(r.user_id) == state.get("user_id")]
        except Exception:
            facts = []

        # Tool definitions, scoped per node by the registry (the builder scopes
        # again — belt and suspenders; the product node ends up with none).
        tool_defs = registry.schemas(node=node) if registry is not None else []

        ctx_state = ContextState(prompt=prompt, tool_defs=tool_defs,
                                 chunks=chunks, memory_facts=facts, history=history,
                                 tool_results=tool_results)
        return build_context(node, request, ctx_state, budget=budget)

    return build_ctx
