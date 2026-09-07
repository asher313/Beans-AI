"""The first agent loop — Stage One's proof of agency (Ch. 15 §15.10).

Wires the three choke points built in Chapter 15 — the model client, the
tool registry with the mock-backed Sunrise tools, and the hand-rolled loop
of Ch. 6 §6.7 — and asks one real question. Every tool call names its node,
so the execution-time allowlist applies, and the transcript keeps the native
tool_use/tool_result pairing. Requires only ANTHROPIC_API_KEY
in .env; no Docker, no database.

Run (from api/, venv active):
    python ../ops/try_beans.py
    python ../ops/try_beans.py "Where is order ORD-10035?"

Try an order that is not Priya's (ORD-10022) and watch the polite refusal:
the security boundary is already on duty.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))

from src.llm.client import LLM, make_tracer  # noqa: E402
from src.tools.registry import ToolRegistry, UserContext  # noqa: E402
from src.tools.sunrise import register_sunrise_tools  # noqa: E402

SYSTEM = (
    "You are Beans, helping a Sunrise Coffee customer with their order. "
    "Use the available tools to look up real data; NEVER guess order "
    "details. Explain what you find plainly and kindly."
)


def agent_loop(llm, registry, messages, user, max_steps=5):
    """Roughly fifteen lines that make everything real (Ch. 2, 6) — and keep
    the provider transcript intact (Ch. 15 §15.13)."""
    for _ in range(max_steps):        # the budget, in code (Ch. 2)
        resp = llm.complete("answer", messages,
                            tools=registry.schemas(node="orders"))
        if not resp.wants_tool:
            return resp.text          # done: a real answer
        # Preserve the pair: the assistant's own returned blocks, then one
        # tool_result per tool_use, matched by id — never flattened prose.
        messages.append({"role": "assistant",
                         "content": resp.content_blocks})
        results = []
        for call in resp.tool_calls:  # the model PROPOSES;
            result = registry.execute(     # the registry disposes
                call.name, call.args, ctx=user, node="orders")
            results.append({"type": "tool_result",
                            "tool_use_id": call.id,
                            "content": json.dumps(result, default=str)})
        messages.append({"role": "user", "content": results})
    return "Let me connect you with our team."


def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else (
        "What's the status of ORD-10021?")
    tracer = make_tracer()            # Langfuse if keys set; no-op otherwise
    llm = LLM(tracer)
    registry = register_sunrise_tools(ToolRegistry(tracer=tracer))
    user = UserContext(user_id="user-priya")

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    print(f"[you] {question}")
    print(f"[beans] {agent_loop(llm, registry, messages, user)}")
    tools_used = [r["tool"] for r in registry.records]
    print(f"[trace] tools executed: {tools_used or 'none'}")


if __name__ == "__main__":
    main()
