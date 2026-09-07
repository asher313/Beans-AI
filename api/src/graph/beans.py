"""The Beans LangGraph workflow (Ch. 6, Ch. 16 §16.4, §16.7).

The graph, drawable on a napkin:

    START -> classify --(product_question)--> product_answer -> END
                       --(order_issue)------> order_loop  <--+  (self-loop while the
                       --(subscription_change)-> subscription |   model requests tools,
                       --(other)------------> escalate -> END |   max 5 steps IN CODE)
    order_loop --(refund intent)--> refund_review --(declined)--> END
                                                 --(cleared)---> refund_gate -> END

refund_review: the $200 cap in code BEFORE any human or model is consulted;
then, above $50, a frontier-model review grounded in the REAL order facts and
the refund policy — in its own checkpointed node, so the interrupt in the next
node can never replay it (Ch. 6 §6.8).
refund_gate: langgraph's interrupt() pauses for human approval — the
checkpoint makes the pause survivable across restarts (Ch. 6). On resume it
executes (with the approval id, idempotently) or declines.

Budgets are code, not prompts (Ch. 2, Ch. 17 §17.5 Gate Three): per-node
step counters, a per-run tool-execution cap, and a per-run estimated-cost
cap. Every registry call names its node, so the execution-time allowlist
applies (Ch. 14 §14.6). Every node is a plain function: unit-tested with a
fake LLM, token-free.
"""
from __future__ import annotations

import json
import operator
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel

from ..config import settings
from ..context.build import ContextBudgetError
from ..tools.registry import ToolRegistry, UserContext
from ..tools.sunrise import REFUND_CAP_USD

MAX_ORDER_STEPS = 5          # the budget, in code (Ch. 2) — not in a prompt
MAX_SUBSCRIPTION_STEPS = 3
REVIEW_THRESHOLD_USD = 50.0  # above this, a frontier "review" pass (Ch. 7)
MAX_TOOL_CALLS_PER_RUN = settings.beans_max_tool_calls_per_run   # 8: the Ch. 2 contract
MAX_COST_USD_PER_RUN = settings.beans_max_cost_usd_per_run

ESCALATION_TEXT = ("I wasn't able to finish this myself, so I'm connecting you with "
                   "our team — a real person will pick this up shortly.")
NO_EVIDENCE_TEXT = ("I don't have that information in our documents, so I won't guess. "
                    "I can connect you with our team if you'd like.")
TOO_LONG_TEXT = ("That message is longer than I can safely process at once. Could you "
                 "shorten it, or split it into smaller questions?")

# The refund policy the review is grounded in (mirrors data/documents/
# refund-policy.md §"What Qualifies"; a real deployment loads the current
# policy version and records it with the decision — Ch. 16 §16.7).
REFUND_POLICY_SUMMARY = (
    "Sunrise refund policy: full refunds for orders delayed more than 5 business days "
    "past the estimated delivery date, packages lost in transit, items damaged on "
    "arrival, wrong items shipped, or the 30-day taste guarantee (tell us within 30 "
    "days of delivery). Refunds go to the original payment method; all refunds are "
    "reviewed by a staff member; refunds over $200 are handled directly by staff."
)


class BeansState(TypedDict, total=False):
    messages: Annotated[list, operator.add]  # appended per step
    category: str                            # classifier's verdict
    steps: int                               # per-node step counter
    tool_calls: int                          # tool executions this run (cap in code)
    cost_usd: float                          # estimated model spend this run (cap in code)
    pending_refund: dict | None              # refund awaiting review + the gate
    refund_review: dict | None               # the review node's verdict
    done: bool
    user_id: str
    session_id: str


class Category(BaseModel):
    label: Literal["product_question", "order_issue", "subscription_change", "other"]


class RefundReview(BaseModel):
    justified: bool
    rationale: str


def _user_ctx(state: BeansState) -> UserContext:
    # The agent acts with the requesting user's rights, at call time —
    # Ch. 14 Principle Two. Customers see public docs only.
    return UserContext(user_id=state.get("user_id", ""), acl=("public",),
                       session_id=state.get("session_id"))


def _last_user_message(state: BeansState) -> str:
    for m in reversed(state.get("messages", [])):
        if m.get("role") == "user":
            return m.get("content", "")
    return ""


def _assistant(text: str, **extra) -> dict:
    return {"role": "assistant", "content": text, **extra}


def _over_run_budget(state: BeansState) -> bool:
    return (state.get("tool_calls", 0) >= MAX_TOOL_CALLS_PER_RUN
            or state.get("cost_usd", 0.0) >= MAX_COST_USD_PER_RUN)


def build_beans_graph(llm, registry: ToolRegistry, build_ctx, checkpointer=None):
    """Compile the Beans graph.

    build_ctx(node, state) -> (messages, manifest): the context builder,
    injected so tests can stub it and production wires the real one.
    """

    def _ctx(node: str, state: BeansState):
        """The builder, with its loud budget failure turned into a fixed reply."""
        try:
            return build_ctx(node, state)
        except ContextBudgetError:
            return None

    def _escalate(state: BeansState, summary: str) -> dict:
        registry.execute("post_escalation", {"summary": summary[:500]},
                         ctx=_user_ctx(state), node="escalate")
        return {"messages": [_assistant(ESCALATION_TEXT)], "done": True}

    def _run_tools(state: BeansState, node: str, resp) -> dict:
        """Execute the model's tool requests through the registry, preserving
        the native transcript: the assistant's returned blocks, then one tool
        message per tool_use (paired by id) — Ch. 15 §15.13."""
        new_messages = [_assistant(resp.text, blocks=list(resp.content_blocks))]
        for call in resp.tool_calls:
            result = registry.execute(call.name, call.args, ctx=_user_ctx(state), node=node)
            new_messages.append({"role": "tool", "tool": call.name, "tool_use_id": call.id,
                                 "content": json.dumps(result, default=str)})
        return {"messages": new_messages,
                "tool_calls": state.get("tool_calls", 0) + len(resp.tool_calls),
                "cost_usd": state.get("cost_usd", 0.0) + getattr(resp, "cost_usd", 0.0)}

    # -- nodes -------------------------------------------------------------
    def classify(state: BeansState):
        built = _ctx("classify", state)
        if built is None:
            return {"category": "other", "messages": [_assistant(TOO_LONG_TEXT)], "done": True}
        msgs, _ = built
        verdict = llm.complete("classify", msgs, schema=Category)  # small model, structured output
        return {"category": verdict.label}

    def product_answer(state: BeansState):
        # RAG node: retrieval arrives via the builder; the node has NO tools —
        # injected text in a product question finds no actions to trigger (Ch. 10).
        built = _ctx("product", state)
        if built is None:
            return {"messages": [_assistant(TOO_LONG_TEXT)], "done": True}
        msgs, manifest = built
        # Explicit abstention branch (Ch. 16 §16.6): with no permitted evidence
        # the CODE declines; the model is never asked to.
        if "chunks" in manifest and not manifest["chunks"]:
            return {"messages": [_assistant(NO_EVIDENCE_TEXT, manifest=manifest)], "done": True}
        resp = llm.complete("answer", msgs)
        manifest["provider_usage"] = {"input_tokens": resp.input_tokens,
                                      "output_tokens": resp.output_tokens,
                                      "cost_usd": getattr(resp, "cost_usd", 0.0),
                                      "stop_reason": resp.stop_reason}
        return {"messages": [_assistant(resp.text, manifest=manifest)],
                "cost_usd": state.get("cost_usd", 0.0) + getattr(resp, "cost_usd", 0.0),
                "done": True}

    def order_loop(state: BeansState):
        steps = state.get("steps", 0)
        if steps >= MAX_ORDER_STEPS or _over_run_budget(state):
            # budget exhausted: graceful exit, in code
            return _escalate(state, f"Order loop hit its budget. Last message: "
                                    f"{_last_user_message(state)[:300]}")

        built = _ctx("orders", state)
        if built is None:
            return {"messages": [_assistant(TOO_LONG_TEXT)], "done": True}
        msgs, _ = built
        resp = llm.complete("answer", msgs, tools=registry.schemas(node="orders"))

        if resp.wants_tool:
            refund = next((c for c in resp.tool_calls if c.name == "issue_refund"), None)
            if refund is not None:
                # Refund intent detected: do NOT execute — route to review + gate.
                return {"pending_refund": {"args": refund.args}, "steps": steps + 1,
                        "cost_usd": state.get("cost_usd", 0.0) + getattr(resp, "cost_usd", 0.0)}
            update = _run_tools(state, "orders", resp)
            update["steps"] = steps + 1
            return update

        return {"messages": [_assistant(resp.text)], "done": True,
                "cost_usd": state.get("cost_usd", 0.0) + getattr(resp, "cost_usd", 0.0)}

    def subscription(state: BeansState):
        steps = state.get("steps", 0)
        if steps >= MAX_SUBSCRIPTION_STEPS or _over_run_budget(state):
            return {"messages": [_assistant(ESCALATION_TEXT)], "done": True}
        built = _ctx("subscription", state)
        if built is None:
            return {"messages": [_assistant(TOO_LONG_TEXT)], "done": True}
        msgs, _ = built
        resp = llm.complete("answer", msgs, tools=registry.schemas(node="subscription"))
        if resp.wants_tool:
            update = _run_tools(state, "subscription", resp)
            update["steps"] = steps + 1
            return update
        return {"messages": [_assistant(resp.text)], "done": True,
                "cost_usd": state.get("cost_usd", 0.0) + getattr(resp, "cost_usd", 0.0)}

    def escalate(state: BeansState):
        return _escalate(state, f"Out-of-scope request: {_last_user_message(state)[:300]}")

    def refund_review(state: BeansState):
        """Cap check, then a grounded frontier review — its own checkpointed
        node, so the interrupt that follows can never replay it (Ch. 6 §6.8)."""
        req = state.get("pending_refund") or {}
        args = req.get("args", {})
        amount = float(args.get("amount_usd", 0))

        # The hard cap, in code, BEFORE any human or model is consulted. The
        # human gate is the second lock, not the first (Ch. 14). The tool
        # re-checks it too — defense in depth.
        if amount > REFUND_CAP_USD:
            return {"messages": [_assistant(
                        f"I can't refund ${amount:.2f} — refunds over "
                        f"${REFUND_CAP_USD:.0f} always go to our team directly. "
                        "I've flagged this for staff to handle personally.")],
                    "pending_refund": None, "refund_review": {"justified": False,
                                                              "rationale": "over cap"},
                    "done": True}

        if amount <= REVIEW_THRESHOLD_USD:
            return {"refund_review": {"justified": True, "rationale": "below review threshold"}}

        # Ground the review in the REAL order facts (through the registry, in
        # the refund step's allowlist) plus the policy — not the model's own
        # proposed arguments alone (Ch. 16 §16.7).
        order = registry.execute("get_order", {"order_id": str(args.get("order_id", ""))},
                                 ctx=_user_ctx(state), node="refund")
        review = llm.complete("review", [
            {"role": "system", "content": (
                "You are a careful reviewer for Sunrise Coffee Roasters. Given the order "
                "record, the refund policy, and the proposed refund, judge whether the stated "
                "reason satisfies the policy for THIS order. Advisory only: a human decides. "
                'Reply as JSON: {"justified": true/false, "rationale": "..."}')},
            {"role": "user", "content": json.dumps({
                "order_record": order, "policy": REFUND_POLICY_SUMMARY,
                "proposed_refund": args}, default=str)},
        ], schema=RefundReview)
        if not review.justified:
            return {"messages": [_assistant(
                        "I looked into this refund but couldn't justify it against our "
                        f"policy ({review.rationale}). I'm handing it to our team to "
                        "review personally.")],
                    "pending_refund": None,
                    "refund_review": {"justified": False, "rationale": review.rationale},
                    "done": True}
        return {"refund_review": {"justified": True, "rationale": review.rationale}}

    def refund_gate(state: BeansState):
        req = state.get("pending_refund") or {}
        args = dict(req.get("args", {}))
        amount = float(args.get("amount_usd", 0))

        # The HITL moment: pause, checkpoint, wait — hours later, another
        # server, doesn't matter (Ch. 6 interrupts). Nothing above this line
        # is nondeterministic, so replay is harmless.
        decision = interrupt({
            "type": "approve_refund",
            "order_id": args.get("order_id"),
            "amount_usd": amount,
            "reason": args.get("reason", ""),
            "user_id": state.get("user_id"),
            "review": state.get("refund_review"),
        })

        if decision and decision.get("approved"):
            # Only THIS resume path sets approved=True on the registry call. The
            # approval id makes execution idempotent: a replayed resume cannot
            # pay twice (Ch. 6 §6.8, Ch. 9 §9.5).
            if decision.get("approval_id"):
                args["approval_id"] = str(decision["approval_id"])
            result = registry.execute("issue_refund", args, ctx=_user_ctx(state),
                                      approved=True, approved_by=decision.get("approved_by"),
                                      node="refund")
            if isinstance(result, dict) and result.get("status") == "issued":
                text = (f"Done — I've refunded ${amount:.2f} to your original payment "
                        f"method for {args.get('order_id')} (reference {result['refund_id']}). "
                        "It usually appears within 3–5 business days.")
            else:
                text = f"The refund could not be completed: {result}"
            return {"messages": [_assistant(text)], "pending_refund": None, "done": True}

        return {"messages": [_assistant(
                    "Our team reviewed this refund and wasn't able to approve it "
                    "automatically. A teammate will follow up with you directly.")],
                "pending_refund": None, "done": True}

    # -- wiring ------------------------------------------------------------
    def route_from_classify(state: BeansState) -> str:
        if state.get("done"):
            return "end"
        return {
            "product_question": "product_answer",
            "order_issue": "order_loop",
            "subscription_change": "subscription",
            "other": "escalate",
        }[state["category"]]

    def route_after_order(state: BeansState) -> str:
        if state.get("pending_refund"):
            return "refund_review"
        return "end" if state.get("done") else "order_loop"

    def route_after_review(state: BeansState) -> str:
        return "end" if state.get("done") else "refund_gate"

    def route_after_subscription(state: BeansState) -> str:
        return "end" if state.get("done") else "subscription"

    g = StateGraph(BeansState)
    g.add_node("classify", classify)
    g.add_node("product_answer", product_answer)
    g.add_node("order_loop", order_loop)
    g.add_node("subscription", subscription)
    g.add_node("escalate", escalate)
    g.add_node("refund_review", refund_review)
    g.add_node("refund_gate", refund_gate)

    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", route_from_classify, {
        "product_answer": "product_answer", "order_loop": "order_loop",
        "subscription": "subscription", "escalate": "escalate", "end": END,
    })
    g.add_conditional_edges("order_loop", route_after_order, {
        "refund_review": "refund_review", "order_loop": "order_loop", "end": END,
    })
    g.add_conditional_edges("refund_review", route_after_review, {
        "refund_gate": "refund_gate", "end": END,
    })
    g.add_conditional_edges("subscription", route_after_subscription, {
        "subscription": "subscription", "end": END,
    })
    g.add_edge("product_answer", END)
    g.add_edge("escalate", END)
    g.add_edge("refund_gate", END)

    return g.compile(checkpointer=checkpointer)
