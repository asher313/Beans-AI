"""Fakes for token-free testing (Ch. 16: 'unit tests inject a fake llm
returning scripted responses, so the graph's routing and gating logic is
verified in milliseconds, token-free')."""
from __future__ import annotations

from collections import defaultdict, deque

from src.llm.client import LLMResponse, ToolCallRequest


def text_response(text: str) -> LLMResponse:
    return LLMResponse(text=text)


def tool_response(name: str, args: dict, call_id: str = "call_1") -> LLMResponse:
    return LLMResponse(text="", tool_calls=[ToolCallRequest(id=call_id, name=name, args=args)])


class FakeLLM:
    """Scripted responses per route. Raises loudly on an unscripted call, so a
    test implicitly asserts which routes were (not) used."""

    def __init__(self) -> None:
        self.scripts: dict[str, deque] = defaultdict(deque)
        self.calls: list[dict] = []

    def script(self, route: str, *responses) -> "FakeLLM":
        self.scripts[route].extend(responses)
        return self

    def complete(self, route, messages, tools=None, schema=None):
        self.calls.append({"route": route, "messages": messages,
                           "tools": tools, "schema": schema})
        if not self.scripts[route]:
            raise AssertionError(f"FakeLLM: no scripted response left for route '{route}'")
        return self.scripts[route].popleft()

    def calls_on(self, route: str) -> list[dict]:
        return [c for c in self.calls if c["route"] == route]


def stub_build_ctx(node: str, state: dict):
    """Minimal context builder stand-in for graph tests."""
    last_user = next((m["content"] for m in reversed(state.get("messages", []))
                      if m.get("role") == "user"), "")
    return ([{"role": "system", "content": f"node:{node}"},
             {"role": "user", "content": last_user}],
            {"node": node})
