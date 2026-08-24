"""The Beans LangGraph workflow (Ch. 6, Ch. 16 §16.4).

The graph, drawable on a napkin:

    START -> classify --(product_question)--> product_answer -> END
                       --(order_issue)------> order_loop  <--+  (self-loop while the
                       --(subscription_change)-> subscription |   model requests tools,
                       --(other)------------> escalate -> END |   max 5 steps IN CODE)
    order_loop --(refund intent)--> refund_gate -> END

refund_gate: checks the $200 cap in code BEFORE any human is asked; refunds
above $50 get a frontier-model review of the justification (Ch. 7); then
langgraph's interrupt() pauses for human approval — the checkpoint makes the
pause survivable across restarts (Ch. 6). On resume it executes or declines.

Every node is a plain function: unit-tested with a fake LLM, token-free.
"""
from __future__ import annotations

import json
import operator
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel

from ..tools.registry import ToolRegistry, UserContext
from ..tools.sunrise import REFUND_CAP_USD

MAX_ORDER_STEPS = 5          # the budget, in code (Ch. 2) — not in a prompt
MAX_SUBSCRIPTION_STEPS = 3
REVIEW_THRESHOLD_USD = 50.0  # above this, a frontier "review" pass (Ch. 7)

ESCALATION_TEXT = ("I wasn't able to finish this myself, so I'm connecting you with "
                   "our team — a real person will pick this up shortly.")


class BeansState(TypedDict, total=False):
    messages: Annotated[list, operator.add]  # appended per step
    category: str                            # classifier's verdict
    steps: int                               # budget counter
    pending_refund: dict | None              # refund awaiting the gate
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


def build_beans_graph(llm, registry: ToolRegistry, build_ctx, checkpointer=None):
    """Compile the Beans graph.

    build_ctx(node, state) -> (messages, manifest): the context builder,
    injected so tests can stub it and production wires the real one.
    """

    # -- nodes -------------------------------------------------------------
    def classify(state: BeansState):
        msgs, _ = build_ctx("classify", state)
        verdict = llm.complete("classify", msgs, schema=Category)  # small model, structured output
        return {"category": verdict.label}

    def product_answer(state: BeansState):
        # RAG node: retrieval arrives via the builder; the node has NO tools —
        # injected text in a product question finds no actions to trigger (Ch. 10).
        msgs, manifest = build_ctx("product", state)
        resp = llm.complete("answer", msgs)
        return {"messages": [{"role": "assistant", "content": resp.text,
                              "manifest": manifest}],
                "done": True}

    def order_loop(state: BeansState):
        steps = state.get("steps", 0)
        if steps >= MAX_ORDER_STEPS:  # budget exhausted: graceful exit, in code
            registry.execute("post_escalation",
                             {"summary": f"Order loop hit step budget. Last message: "
                                         f"{_last_user_message(state)[:300]}"},
                             ctx=_user_ctx(state))
            return {"messages": [{"role": "assistant", "content": ESCALATION_TEXT}], "done": True}

        msgs, _ = build_ctx("orders", state)
        resp = llm.complete("answer", msgs, tools=registry.schemas(node="orders"))

        if resp.wants_tool:
            refund = next((c for c in resp.tool_calls if c.name == "issue_refund"), None)
            if refund is not None:
                # Refund intent detected: do NOT execute — route to the gate.
                return {"pending_refund": {"args": refund.args}, "steps": steps + 1}
            new_messages = []
            for call in resp.tool_calls:
                result = registry.execute(call.name, call.args, ctx=_user_ctx(state))
                new_messages.append({"role": "tool", "tool": call.name,
                                     "content": json.dumps(result, default=str)})
            return {"messages": new_messages, "steps": steps + 1}

        return {"messages": [{"role": "assistant", "content": resp.text}], "done": True}

    def subscription(state: BeansState):
        steps = state.get("steps", 0)
        if steps >= MAX_SUBSCRIPTION_STEPS:
            return {"messages": [{"role": "assistant", "content": ESCALATION_TEXT}], "done": True}
        msgs, _ = build_ctx("subscription", state)
        resp = llm.complete("answer", msgs, tools=registry.schemas(node="subscription"))
        if resp.wants_tool:
            new_messages = []
            for call in resp.tool_calls:
                result = registry.execute(call.name, call.args, ctx=_user_ctx(state))
                new_messages.append({"role": "tool", "tool": call.name,
                                     "content": json.dumps(result, default=str)})
            return {"messages": new_messages, "steps": steps + 1}
        return {"messages": [{"role": "assistant", "content": resp.text}], "done": True}

    def escalate(state: BeansState):
        registry.execute(
            "post_escalation",
            {"summary": f"Out-of-scope request: {_last_user_message(state)[:300]}"},
            ctx=_user_ctx(state),
        )
        return {"messages": [{"role": "assistant", "content": ESCALATION_TEXT}], "done": True}

    def refund_gate(state: BeansState):
        req = state.get("pending_refund") or {}
        args = req.get("args", {})
        amount = float(args.get("amount_usd", 0))

        # The hard cap, in code, BEFORE any human is asked. The human gate is
        # the second lock, not the first (Ch. 14). The tool re-checks it too —
        # defense in depth.
        if amount > REFUND_CAP_USD:
            return {"messages": [{"role": "assistant", "content": (
                        f"I can't refund ${amount:.2f} — refunds over "
                        f"${REFUND_CAP_USD:.0f} always go to our team directly. "
                        "I've flagged this for staff to handle personally.")}],
                    "pending_refund": None, "done": True}

        # Refunds above $50 get a frontier-model second look at the
        # justification before we interrupt a human (Ch. 7 "Back at Sunrise").
        # NOTE: interrupt() replays this node on resume, so this review call
        # runs again then — it is idempotent and its cost is accepted.
        if amount > REVIEW_THRESHOLD_USD:
            review = llm.complete("review", [
                {"role": "system", "content": (
                    "You are a careful reviewer for Sunrise Coffee. Given a proposed refund, "
                    "judge whether the stated reason justifies it under normal retail policy. "
                    'Reply as JSON: {"justified": true/false, "rationale": "..."}')},
                {"role": "user", "content": json.dumps(args)},
            ], schema=RefundReview)
            if not review.justified:
                return {"messages": [{"role": "assistant", "content": (
                            "I looked into this refund but couldn't justify it against our "
                            f"policy ({review.rationale}). I'm handing it to our team to "
                            "review personally.")}],
                        "pending_refund": None, "done": True}

        # The HITL moment: pause, checkpoint, wait — hours later, another
        # server, doesn't matter (Ch. 6 interrupts).
        decision = interrupt({
            "type": "approve_refund",
            "order_id": args.get("order_id"),
            "amount_usd": amount,
            "reason": args.get("reason", ""),
            "user_id": state.get("user_id"),
        })

        if decision and decision.get("approved"):
            # Only THIS resume path sets approved=True on the registry call.
            result = registry.execute("issue_refund", args, ctx=_user_ctx(state),
                                      approved=True, approved_by=decision.get("approved_by"))
            if isinstance(result, dict) and result.get("status") == "issued":
                text = (f"Done — I've refunded ${amount:.2f} to your original payment "
                        f"method for {args.get('order_id')} (reference {result['refund_id']}). "
                        "It usually appears within 3–5 business days.")
            else:
                text = f"The refund could not be completed: {result}"
            return {"messages": [{"role": "assistant", "content": text}],
                    "pending_refund": None, "done": True}

        return {"messages": [{"role": "assistant", "content": (
                    "Our team reviewed this refund and wasn't able to approve it "
                    "automatically. A teammate will follow up with you directly.")}],
                "pending_refund": None, "done": True}

    # -- wiring ------------------------------------------------------------
    def route_from_classify(state: BeansState) -> str:
        return {
            "product_question": "product_answer",
            "order_issue": "order_loop",
            "subscription_change": "subscription",
            "other": "escalate",
        }[state["category"]]

    def route_after_order(state: BeansState) -> str:
        if state.get("pending_refund"):
            return "refund_gate"
        return "end" if state.get("done") else "order_loop"

    def route_after_subscription(state: BeansState) -> str:
        return "end" if state.get("done") else "subscription"

    g = StateGraph(BeansState)
    g.add_node("classify", classify)
    g.add_node("product_answer", product_answer)
    g.add_node("order_loop", order_loop)
    g.add_node("subscription", subscription)
    g.add_node("escalate", escalate)
    g.add_node("refund_gate", refund_gate)

    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", route_from_classify, {
        "product_answer": "product_answer", "order_loop": "order_loop",
        "subscription": "subscription", "escalate": "escalate",
    })
    g.add_conditional_edges("order_loop", route_after_order, {
        "refund_gate": "refund_gate", "order_loop": "order_loop", "end": END,
    })
    g.add_conditional_edges("subscription", route_after_subscription, {
        "subscription": "subscription", "end": END,
    })
    g.add_edge("product_answer", END)
    g.add_edge("escalate", END)
    g.add_edge("refund_gate", END)

    return g.compile(checkpointer=checkpointer)
