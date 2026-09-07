"""The tool registry — one gate for everything (Ch. 9 §9.4, Ch. 15 §15.10).

Every tool call, regardless of which tool, passes the same seven checks, in
order. This file is the tools layer's entire contract, implemented verbatim:

  1. VALIDATE the model's arguments against the tool's JSON schema.
  2. AUTHORIZE as the requesting human user — the agent acts with the
     customer's rights, never god-mode credentials (Ch. 14, Principle Two:
     this is what bounds the confused deputy's blast radius).
  3. GATE by tier — read / reversible / irreversible; irreversible requires
     an approval flag that only the HITL resume path sets.
  4. TIME-LIMIT execution so a hung external service cannot hang the agent.
  5. Return ERRORS AS INFORMATION — informative strings into context, never
     exceptions crashing the loop.
  6. RECORD everything — tool, args, result, tier, approver — to the
     tool_calls table and the tracer (audit trail + debugging lifeline).
  7. TRIM the result to the fields the model needs.

Plus the Ch. 14 §14.5 kill switch: a per-tool flag checked on every call.

And the execution-time ALLOWLIST (Ch. 14 §14.6): omitting a tool from a
node's schema list reduces exposure, but enforcement is code refusing a
disallowed call. execute(..., node=...) refuses any tool outside that node's
NODE_TOOLS entry, whatever the model asked for.
"""
from __future__ import annotations

import concurrent.futures
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable

import jsonschema

from ..config import settings

Tier = str  # "read" | "reversible" | "irreversible"
VALID_TIERS = ("read", "reversible", "irreversible")


@dataclass(frozen=True)
class UserContext:
    """Who is asking. Required on every call — no user, no tool (check 2)."""
    user_id: str
    acl: tuple[str, ...] = ("public",)  # permitted document ACL values for retrieval
    role: str = "customer"              # "customer" | "staff"
    session_id: str | None = None


@dataclass
class ToolSpec:
    name: str
    description: str  # tool descriptions are prompts — write them sharply (Ch. 9 §9.1)
    input_schema: dict
    tier: Tier
    handler: Callable[[dict, UserContext], Any]
    keep_fields: tuple[str, ...] | None = None  # check 7: trim to these fields
    timeout_s: float = 10.0

    def __post_init__(self) -> None:
        if self.tier not in VALID_TIERS:
            raise ValueError(f"Unknown tier {self.tier!r} for tool {self.name}")


class ToolRegistry:
    def __init__(
        self,
        tracer=None,
        recorder: Callable[[dict], None] | None = None,
        disabled: Iterable[str] | None = None,
    ) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.tracer = tracer
        # recorder persists to the tool_calls table in production; tests inject
        # an in-memory list.
        self.records: list[dict] = []
        self._recorder = recorder
        # Kill switch (Ch. 14 §14.5): flip a flag, tool is off globally in seconds.
        self.disabled: set[str] = set(disabled) if disabled is not None else settings.disabled_tools()

    # -- registration ------------------------------------------------------
    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def schemas(self, node: str | None = None) -> list[dict]:
        """Tool definitions in provider format, optionally scoped per graph node
        (Ch. 10: scoping the toolset is both a quality and a security measure)."""
        names = NODE_TOOLS.get(node) if node is not None else list(self._tools)
        if names is None:
            names = list(self._tools)
        return [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for n in names
            if (t := self._tools.get(n)) is not None
        ]

    def tiers(self) -> dict[str, Tier]:
        return {n: t.tier for n, t in self._tools.items()}

    # -- the gate ----------------------------------------------------------
    def execute(
        self,
        name: str,
        args: dict,
        ctx: UserContext | None,
        approved: bool = False,
        approved_by: str | None = None,
        node: str | None = None,
    ) -> Any:
        """Run one tool call through all seven checks. Returns the (trimmed)
        result, or an informative error string (check 5) — never raises for
        expected failure modes. `node` names the workflow step making the
        call; when given, only that step's allowlisted tools may run."""
        t0 = time.time()
        tool = self._tools.get(name)
        if tool is None:
            return self._finish(name, args, ctx, None, approved_by, t0, node,
                                f"Unknown tool '{name}'. Available: {sorted(self._tools)}.")

        # Execution-time allowlist (Ch. 14 §14.6): the schema list shown to the
        # model is exposure control; THIS is enforcement.
        if node is not None and name not in NODE_TOOLS.get(node, []):
            return self._finish(name, args, ctx, tool, approved_by, t0, node,
                                f"'{name}' is not permitted in the '{node}' step. "
                                f"Allowed here: {NODE_TOOLS.get(node, [])}. Not executed.")

        # Kill switch check (Ch. 14): disabled tools refuse before anything runs.
        if name in self.disabled:
            return self._finish(name, args, ctx, tool, approved_by, t0, node,
                                f"The '{name}' tool is temporarily disabled by staff. "
                                "Apologize and offer to escalate to the team.")

        # 1. Validate args against the JSON schema — never trust, always verify.
        try:
            jsonschema.validate(instance=args, schema=tool.input_schema)
        except jsonschema.ValidationError as e:
            return self._finish(name, args, ctx, tool, approved_by, t0, node,
                                f"Invalid arguments for {name}: {e.message}")

        # 2. Authorize as the requesting user — user context is mandatory.
        if ctx is None or not ctx.user_id:
            return self._finish(name, args, ctx, tool, approved_by, t0, node,
                                f"Cannot run {name}: no authenticated user context. "
                                "Tools only act on behalf of a known user.")

        # 3. Gate by tier. Irreversible actions require the approved flag that
        #    only the HITL resume path sets — an instruction in a prompt cannot
        #    set it (Ch. 14, Principle One: code, not prompts, is the boundary).
        if tool.tier == "irreversible" and not approved:
            return self._finish(name, args, ctx, tool, approved_by, t0, node,
                                f"{name} is an irreversible action and requires human approval. "
                                "It was not executed. Route this request through the approval flow.")

        # 4 & 5. Time-limited execution; failures become informative strings.
        # No `with` block here: the context manager would wait for the worker
        # thread on exit, so a hung handler would hang the agent anyway.
        # shutdown(wait=False) abandons the stuck thread instead. NOTE: a
        # timeout means WE stopped waiting; it does not prove the external
        # action stopped (Ch. 9 §9.5) — reconcile uncertain outcomes.
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(tool.handler, args, ctx)
        try:
            result = fut.result(timeout=tool.timeout_s)
        except concurrent.futures.TimeoutError:
            result = (f"{name} timed out after {tool.timeout_s}s. The backing service may be "
                      "down — tell the customer and offer to escalate.")
        except Exception as e:  # noqa: BLE001 — errors are information, not crashes
            result = f"{name} failed: {type(e).__name__}: {e}"
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        # 7. Trim the result before it enters context — needed fields only.
        result = self._trim(tool, result)

        # 6. Record everything (also done for refusals via _finish).
        return self._finish(name, args, ctx, tool, approved_by if approved else None, t0, node, result)

    # -- internals ---------------------------------------------------------
    @staticmethod
    def _trim(tool: ToolSpec, result: Any) -> Any:
        if tool.keep_fields and isinstance(result, dict):
            return {k: v for k, v in result.items() if k in tool.keep_fields}
        return result

    def _finish(self, name, args, ctx, tool, approved_by, t0, node, result) -> Any:
        latency_ms = int((time.time() - t0) * 1000)
        record = {
            "tool": name,
            "args": args,
            "result": result,
            "tier": tool.tier if tool else "unknown",
            "user_id": ctx.user_id if ctx else None,
            "session_id": ctx.session_id if ctx else None,
            "approved_by": approved_by,
            "node": node,
            "latency_ms": latency_ms,
            "ok": not isinstance(result, str) or not _looks_like_error(result),
        }
        self.records.append(record)
        if self._recorder:
            # The recorder decides its own failure policy: soft for telemetry
            # tiers, LOUD for consequential writes (see make_db_recorder).
            self._recorder(record)
        try:
            if self.tracer is not None:
                self.tracer.log_tool(**record)
        except Exception:
            pass  # diagnostic tracing must never take the agent down
        return result


def _looks_like_error(s: str) -> bool:
    lowered = s.lower()
    return any(w in lowered for w in ("invalid", "failed", "timed out", "unknown tool",
                                      "not found", "refused", "no authenticated",
                                      "requires human approval", "disabled", "not permitted"))


# Per-node tool scoping (Ch. 10 §10.2): the product node gets NO tools — a
# knowledge-only node with nothing to trigger is attack-surface reduction.
# execute(node=...) enforces the same table at execution time (Ch. 14 §14.6).
NODE_TOOLS: dict[str, list[str]] = {
    "classify": [],
    "product": [],
    "orders": ["get_order", "get_subscription", "check_shipping_status", "issue_refund"],
    "subscription": ["get_subscription", "pause_subscription", "resume_subscription"],
    "escalate": ["post_escalation"],
    "refund": ["get_order", "issue_refund"],   # get_order grounds the review (Ch. 16 §16.7)
}


def make_db_recorder(db_session_factory, strict_tiers: tuple[str, ...] = ("irreversible",)):
    """Production recorder: persists each call to the tool_calls table (check 6).

    For consequential (irreversible) actions a failed audit write is NOT
    swallowed: it raises, so the caller learns the ledger is broken before
    another money-moving call runs (Ch. 9 §9.5, Ch. 16 §16.7). Failures
    recording read/reversible calls stay soft, like telemetry."""
    def _record(rec: dict) -> None:
        import json as _json
        import uuid as _uuid

        from ..db.models import ToolCall

        def _uuid_or_none(v):
            try:
                return _uuid.UUID(v) if v else None
            except (ValueError, AttributeError, TypeError):
                return None

        try:
            with db_session_factory() as s:
                s.add(ToolCall(
                    session_id=_uuid_or_none(rec.get("session_id")),
                    tool=rec["tool"],
                    args=rec["args"],
                    result=rec["result"] if isinstance(rec["result"], dict)
                    else {"text": _json.dumps(rec["result"], default=str)},
                    tier=rec["tier"],
                    approved_by=None,   # approver identity lives in the approvals table
                    latency_ms=rec["latency_ms"],
                ))
        except Exception:
            if rec.get("tier") in strict_tiers:
                raise
    return _record
