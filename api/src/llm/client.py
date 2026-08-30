"""The model client — choke point one (Ch. 7, Ch. 15 §15.8).

Every model call Beans ever makes flows through the one class in this file.
It owns: the routing cascade (route -> tier -> model ID), retries with
exponential backoff (retrying only rate limits and server errors), structured-
output validation with exactly one repair round-trip, and per-call trace
logging (route, model, tokens, latency, cost).

NO OTHER FILE IN THIS PROJECT MAY IMPORT THE `anthropic` SDK. That single
choke point is what lets Beans swap models in one file when the market shifts
(separation of concerns, Ch. 4) and is one of the three components whose
instrumentation traces the entire system (Ch. 12 §12.2).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Type

from pydantic import BaseModel, ValidationError

from ..config import settings

# Route table: task shape -> model tier (Ch. 7 §7.4 routing cascade).
# classify: cheap and constant (60-80% of calls); answer: the workhorse;
# review: frontier reasoning reserved for refund-justification review (Ch. 7).
ROUTES: dict[str, dict[str, Any]] = {
    "classify": {"tier": "small", "max_tokens": 200},
    "answer": {"tier": "mid", "max_tokens": 1024},
    "review": {"tier": "frontier", "max_tokens": 1024},
}

# Snapshot pricing, USD per million tokens (verify against current provider docs
# before trusting cost dashboards — Ch. 18 §18.1: snapshot knowledge).
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "small": (1.00, 5.00),
    "mid": (3.00, 15.00),
    "frontier": (15.00, 75.00),
}

RETRYABLE_STATUS = {429}  # plus every 5xx


class StructuredOutputError(RuntimeError):
    """Raised when the model's JSON fails validation even after the one repair
    round-trip. Callers get a loud error, never a silent None (Ch. 7 §7.5:
    downstream code never touches unvalidated model output)."""


@dataclass
class ToolCallRequest:
    """The model's structured request to use a tool — a proposal, never an action
    (Ch. 9 §9.1: the model proposes; code disposes)."""
    id: str
    name: str
    args: dict


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None

    @property
    def wants_tool(self) -> bool:
        return bool(self.tool_calls)


# --------------------------------------------------------------------------
# Tracing (Ch. 12): a tiny interface so the client never depends on a vendor.
# Langfuse if configured; a no-op otherwise. Traces contain prompts, i.e. user
# data — the real deployment gives them database-grade protection (Ch. 12).
# --------------------------------------------------------------------------
class NoopTracer:
    def log_llm(self, **kw) -> None:  # noqa: D102
        pass

    def log_tool(self, **kw) -> None:
        pass

    def log_retrieval(self, **kw) -> None:
        pass


class LangfuseTracer(NoopTracer):
    def __init__(self) -> None:
        from langfuse import Langfuse  # lazy: only imported when configured

        self._lf = Langfuse(
            host=settings.langfuse_host,
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
        )

    def log_llm(self, *, route: str, model: str, input_tokens: int, output_tokens: int,
                latency_s: float, cost_usd: float, **kw) -> None:
        meta = {"latency_s": round(latency_s, 3), "cost_usd": round(cost_usd, 6), **kw}
        usage = {"input": input_tokens, "output": output_tokens}
        try:
            if hasattr(self._lf, "start_generation"):      # langfuse v3
                gen = self._lf.start_generation(name=f"llm.{route}", model=model, metadata=meta)
                gen.update(usage_details=usage)
                gen.end()
            else:                                          # langfuse v2
                self._lf.generation(name=f"llm.{route}", model=model, usage=usage, metadata=meta)
        except Exception:
            pass  # tracing must never take the agent down

    def _event(self, name: str, meta: dict) -> None:
        try:
            if hasattr(self._lf, "create_event"):          # langfuse v3
                self._lf.create_event(name=name, metadata=meta)
            else:                                          # langfuse v2
                self._lf.event(name=name, metadata=meta)
        except Exception:
            pass

    def log_tool(self, **kw) -> None:
        self._event(f"tool.{kw.get('tool', 'unknown')}", kw)

    def log_retrieval(self, **kw) -> None:
        self._event("retrieval", kw)


def make_tracer() -> NoopTracer:
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        try:
            return LangfuseTracer()
        except Exception:  # tracing must never take the agent down
            return NoopTracer()
    return NoopTracer()


# --------------------------------------------------------------------------
# The client
# --------------------------------------------------------------------------
def _split_system(messages: list[dict]) -> tuple[str, list[dict]]:
    """Anthropic takes the system prompt as a separate parameter; our internal
    message format carries it as a leading {"role": "system"} entry."""
    system_parts, rest = [], []
    for m in messages:
        if m["role"] == "system":
            system_parts.append(m["content"])
        elif m["role"] == "tool":
            # Tool results already flattened to labeled text by the context builder.
            rest.append({"role": "user", "content": f"[tool result]\n{m['content']}"})
        else:
            rest.append({"role": m["role"], "content": m["content"]})
    return "\n\n".join(system_parts), rest


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        if t.endswith("```"):
            t = t[: -3]
        if t.startswith("json"):
            t = t[4:]
    return t.strip()


class LLM:
    """The single door to every model provider."""

    def __init__(self, tracer: NoopTracer | None = None) -> None:
        self.tracer = tracer or NoopTracer()
        self._client = None  # constructed lazily so importing this module needs no key

    @property
    def client(self):
        if self._client is None:
            import anthropic  # the ONLY import of the provider SDK in the project

            self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        return self._client

    def complete(
        self,
        route: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        schema: Type[BaseModel] | None = None,
        _repairing: bool = False,
    ):
        """Run one model call on the named route.

        Returns an LLMResponse, or — when `schema` is given — a validated
        instance of that Pydantic model (with one repair round-trip on invalid
        JSON, then StructuredOutputError; Ch. 7 §7.5)."""
        cfg = ROUTES[route]
        model = settings.model_for_tier(cfg["tier"])
        system, msgs = _split_system(messages)

        raw, latency = self._call_with_retries(model, cfg["max_tokens"], system, msgs, tools)
        resp = self._parse(raw, model)

        cost = self._cost(cfg["tier"], resp.input_tokens, resp.output_tokens)
        # Every call traced: route, model, tokens, latency, cost (Ch. 12 §12.2).
        self.tracer.log_llm(
            route=route, model=model, input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens, latency_s=latency, cost_usd=cost,
        )

        if schema is None:
            return resp
        try:
            return schema.model_validate_json(_strip_fences(resp.text))
        except ValidationError as e:
            if _repairing:
                raise StructuredOutputError(
                    f"Model output failed {schema.__name__} validation even after one "
                    f"repair attempt on route '{route}': {e}"
                ) from e
            # Exactly one repair round-trip (Ch. 7 §7.5).
            repair = messages + [
                {"role": "assistant", "content": resp.text},
                {"role": "user", "content": (
                    f"That JSON was invalid: {e}. "
                    "Reply with ONLY valid JSON matching the schema — no prose, no fences."
                )},
            ]
            return self.complete(route, repair, tools=tools, schema=schema, _repairing=True)

    # -- internals ---------------------------------------------------------
    def _call_with_retries(self, model, max_tokens, system, msgs, tools):
        import anthropic

        last_err: Exception | None = None
        for attempt in range(3):  # up to 3 tries
            try:
                t0 = time.time()
                kwargs: dict[str, Any] = dict(model=model, max_tokens=max_tokens, messages=msgs)
                if system:
                    kwargs["system"] = system
                if tools:
                    kwargs["tools"] = tools
                return self.client.messages.create(**kwargs), time.time() - t0
            except anthropic.APIStatusError as e:
                # Retry only rate limits and server errors; our own bad requests
                # (4xx) are bugs to surface, not to retry (Ch. 7 §7.6).
                retryable = e.status_code in RETRYABLE_STATUS or e.status_code >= 500
                if not retryable or attempt == 2:
                    raise
                last_err = e
            except anthropic.APIConnectionError as e:
                if attempt == 2:
                    raise
                last_err = e
            time.sleep(2 ** attempt)  # 1s, then 2s
        raise last_err  # unreachable, for the type checker

    @staticmethod
    def _parse(raw: Any, model: str) -> LLMResponse:
        text_parts, tool_calls = [], []
        for block in raw.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCallRequest(id=block.id, name=block.name, args=dict(block.input)))
        return LLMResponse(
            text="".join(text_parts),
            tool_calls=tool_calls,
            model=model,
            input_tokens=raw.usage.input_tokens,
            output_tokens=raw.usage.output_tokens,
            stop_reason=raw.stop_reason,
        )

    @staticmethod
    def _cost(tier: str, input_tokens: int, output_tokens: int) -> float:
        p_in, p_out = PRICES_PER_MTOK[tier]
        return (input_tokens * p_in + output_tokens * p_out) / 1_000_000
