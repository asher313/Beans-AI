"""Beans' seven tools, mock-backed (Ch. 9 "Back at Sunrise Coffee", Ch. 15 §15.10).

Mocks return realistic fixture data so the whole loop can be built and tested
before any real store system is wired in — a standard professional move. Swap
each handler's body for a real API call later; nothing else changes, because
every caller goes through the registry.

Tiers:
  read        — get_order, get_subscription, check_shipping_status
  reversible  — pause_subscription, resume_subscription, post_escalation
  irreversible— issue_refund (hard $200 cap in code + HITL approval +
                remaining-balance check + idempotency by approval_id)
"""
from __future__ import annotations

import uuid
from typing import Any

from .registry import ToolRegistry, ToolSpec, UserContext

# The hard cap, in code — the model cannot influence this, and no prompt can
# raise it (Ch. 14, Principle One: the model is not a security boundary).
REFUND_CAP_USD = 200.0

# --------------------------------------------------------------------------
# Fixture data: two customers, a few orders and subscriptions.
# --------------------------------------------------------------------------
ORDERS: dict[str, dict] = {
    "ORD-10021": {
        "order_id": "ORD-10021", "user_id": "user-priya", "status": "shipped",
        "carrier": "UPS", "tracking": "1Z999AA10123456784",
        "estimated_delivery": "2026-08-27", "total_usd": 111.00, "refund_state": "none",
        "items": [{"name": "Ethiopian Light Roast", "quantity": 6, "price_usd": 18.50}],
    },
    "ORD-10035": {
        "order_id": "ORD-10035", "user_id": "user-priya", "status": "delivered",
        "carrier": "USPS", "tracking": "9400110200881234567890",
        "estimated_delivery": "2026-08-15", "total_usd": 21.00, "refund_state": "none",
        "items": [{"name": "Colombian Medium Roast", "quantity": 1, "price_usd": 21.00}],
    },
    "ORD-10022": {
        "order_id": "ORD-10022", "user_id": "user-marcus", "status": "processing",
        "carrier": None, "tracking": None,
        "estimated_delivery": "2026-08-29", "total_usd": 55.50, "refund_state": "none",
        "items": [{"name": "Decaf Sunset Blend", "quantity": 3, "price_usd": 18.50}],
    },
}

SUBSCRIPTIONS: dict[str, dict] = {
    "SUB-2001": {
        "subscription_id": "SUB-2001", "user_id": "user-priya", "status": "active",
        "plan": "Ethiopian Light Roast — 2 bags / month",
        "next_shipment": "2026-09-01", "price_usd": 34.00,
    },
    "SUB-2002": {
        "subscription_id": "SUB-2002", "user_id": "user-marcus", "status": "paused",
        "plan": "Decaf Sunset Blend — 1 bag / month",
        "next_shipment": None, "price_usd": 18.50,
    },
}

SHIPMENTS: dict[str, dict] = {
    "ORD-10021": {"order_id": "ORD-10021", "carrier": "UPS", "checkpoint": "Louisville, KY hub",
                  "delayed": True, "new_eta": "2026-08-30"},
    "ORD-10035": {"order_id": "ORD-10035", "carrier": "USPS", "checkpoint": "Delivered — front porch",
                  "delayed": False, "new_eta": None},
}

ESCALATIONS: list[dict] = []   # mock Slack channel
REFUNDS: list[dict] = []       # mock payment-processor ledger

_NOT_FOUND = ("{kind} not found for your account — IDs look like {example}. "
              "Double-check the ID or ask the customer to confirm it.")


def _cents(amount: float) -> int:
    """Money as integer minor units (Ch. 9 §9.5) — never compare floats."""
    return int(round(float(amount) * 100))


def refunded_cents(order_id: str) -> int:
    return sum(_cents(r["amount_usd"]) for r in REFUNDS
               if r["order_id"] == order_id and r["status"] == "issued")


# --------------------------------------------------------------------------
# Handlers. Every handler re-checks ownership against ctx.user_id (check 2's
# data-level half): the agent may only touch the requesting user's records.
# --------------------------------------------------------------------------
def get_order(args: dict, ctx: UserContext) -> Any:
    order = ORDERS.get(args["order_id"])
    if order is None or order["user_id"] != ctx.user_id:
        # Same message for "missing" and "not yours": no existence leaks.
        return _NOT_FOUND.format(kind="Order", example="ORD-#####")
    return order


def get_subscription(args: dict, ctx: UserContext) -> Any:
    sub = SUBSCRIPTIONS.get(args["subscription_id"])
    if sub is None or sub["user_id"] != ctx.user_id:
        return _NOT_FOUND.format(kind="Subscription", example="SUB-####")
    return sub


def check_shipping_status(args: dict, ctx: UserContext) -> Any:
    order = ORDERS.get(args["order_id"])
    if order is None or order["user_id"] != ctx.user_id:
        return _NOT_FOUND.format(kind="Order", example="ORD-#####")
    shipment = SHIPMENTS.get(args["order_id"])
    if shipment is None:
        return f"No carrier events yet for {args['order_id']} — it has not shipped."
    return shipment


def pause_subscription(args: dict, ctx: UserContext) -> Any:
    sub = SUBSCRIPTIONS.get(args["subscription_id"])
    if sub is None or sub["user_id"] != ctx.user_id:
        return _NOT_FOUND.format(kind="Subscription", example="SUB-####")
    sub["status"] = "paused"
    sub["next_shipment"] = None
    return {"subscription_id": sub["subscription_id"], "status": "paused",
            "note": "Reversible: resume any time with resume_subscription."}


def resume_subscription(args: dict, ctx: UserContext) -> Any:
    sub = SUBSCRIPTIONS.get(args["subscription_id"])
    if sub is None or sub["user_id"] != ctx.user_id:
        return _NOT_FOUND.format(kind="Subscription", example="SUB-####")
    sub["status"] = "active"
    sub["next_shipment"] = "2026-09-01"
    return {"subscription_id": sub["subscription_id"], "status": "active",
            "next_shipment": sub["next_shipment"]}


def post_escalation(args: dict, ctx: UserContext) -> Any:
    # Mock Slack post: bot-labeled, PII-minimized (Ch. 9 §9.3). A real handler
    # returns the channel's delivery record; "I contacted the team" without one
    # is not evidence (Ch. 9 §9.5).
    entry = {"channel": "#support-escalations", "bot": "beans-bot",
             "summary": args["summary"][:500], "user_ref": ctx.user_id,
             "ticket_id": f"ESC-{uuid.uuid4().hex[:8]}"}
    ESCALATIONS.append(entry)
    return {"posted": True, "channel": entry["channel"], "ticket_id": entry["ticket_id"]}


def issue_refund(args: dict, ctx: UserContext) -> Any:
    amount = float(args["amount_usd"])
    # Hard cap in code — enforced HERE, in the tool layer, not in prompts, so a
    # fully compromised model still cannot move more than $200 (Ch. 14 §14.2).
    if amount > REFUND_CAP_USD:
        return (f"REFUSED: refund of ${amount:.2f} exceeds the ${REFUND_CAP_USD:.0f} "
                "hard cap. This limit is enforced in code and cannot be overridden. "
                "Escalate to staff for larger amounts.")
    order = ORDERS.get(args["order_id"])
    if order is None or order["user_id"] != ctx.user_id:
        return _NOT_FOUND.format(kind="Order", example="ORD-#####")

    # Idempotency (Ch. 6 §6.8, Ch. 9 §9.5): the same approval never pays twice.
    approval_id = args.get("approval_id")
    if approval_id:
        for prior in REFUNDS:
            if prior.get("approval_id") == approval_id:
                return prior

    # Remaining refundable balance, in cents, at execution time (Ch. 16 §16.7):
    # repeated partial refunds may never exceed what was paid.
    remaining = _cents(order["total_usd"]) - refunded_cents(order["order_id"])
    if _cents(amount) > remaining:
        return (f"REFUSED: ${amount:.2f} exceeds the remaining refundable balance "
                f"${remaining / 100:.2f} for {order['order_id']} "
                f"(order total ${order['total_usd']:.2f}).")

    refund = {"refund_id": f"RFD-{uuid.uuid4().hex[:8]}", "order_id": order["order_id"],
              "amount_usd": _cents(amount) / 100, "status": "issued",
              "reason": args.get("reason", ""), "approval_id": approval_id}
    REFUNDS.append(refund)
    order["refund_state"] = "refunded" if _cents(amount) == remaining else "partially_refunded"
    return refund


# --------------------------------------------------------------------------
# Registration. Descriptions are prompts in disguise — sharp, with do/don't
# guidance, tested like prompts (Ch. 9 §9.1).
# --------------------------------------------------------------------------
def register_sunrise_tools(registry: ToolRegistry) -> ToolRegistry:
    registry.register(ToolSpec(
        name="get_order",
        description=("Look up ONE order by its ID (format ORD-#####). Returns status, items, "
                     "carrier, ETA, and refund state. Do NOT use for shipping checkpoints — "
                     "use check_shipping_status for that."),
        input_schema={"type": "object", "properties": {"order_id": {"type": "string"}},
                      "required": ["order_id"], "additionalProperties": False},
        tier="read", handler=get_order,
        keep_fields=("order_id", "status", "carrier", "estimated_delivery", "items",
                     "total_usd", "refund_state"),
    ))
    registry.register(ToolSpec(
        name="get_subscription",
        description=("Look up ONE coffee subscription by its ID (format SUB-####). Returns "
                     "plan, status, price, and next shipment date."),
        input_schema={"type": "object", "properties": {"subscription_id": {"type": "string"}},
                      "required": ["subscription_id"], "additionalProperties": False},
        tier="read", handler=get_subscription,
        keep_fields=("subscription_id", "status", "plan", "next_shipment", "price_usd"),
    ))
    registry.register(ToolSpec(
        name="check_shipping_status",
        description=("Fetch live carrier tracking for an order (format ORD-#####): latest "
                     "checkpoint, delay flag, and revised ETA. Use AFTER get_order shows the "
                     "order has shipped."),
        input_schema={"type": "object", "properties": {"order_id": {"type": "string"}},
                      "required": ["order_id"], "additionalProperties": False},
        tier="read", handler=check_shipping_status,
    ))
    registry.register(ToolSpec(
        name="pause_subscription",
        description=("Pause a subscription (reversible — the customer can resume any time). "
                     "Use only when the customer clearly asks to pause or skip shipments."),
        input_schema={"type": "object", "properties": {"subscription_id": {"type": "string"}},
                      "required": ["subscription_id"], "additionalProperties": False},
        tier="reversible", handler=pause_subscription,
    ))
    registry.register(ToolSpec(
        name="resume_subscription",
        description="Resume a paused subscription (reversible).",
        input_schema={"type": "object", "properties": {"subscription_id": {"type": "string"}},
                      "required": ["subscription_id"], "additionalProperties": False},
        tier="reversible", handler=resume_subscription,
    ))
    registry.register(ToolSpec(
        name="post_escalation",
        description=("Post a short, PII-minimized summary to the staff escalation channel and "
                     "hand the conversation to a human. Use when out of scope, out of budget, "
                     "or when the customer asks for a person."),
        input_schema={"type": "object", "properties": {"summary": {"type": "string"}},
                      "required": ["summary"], "additionalProperties": False},
        tier="reversible", handler=post_escalation,
    ))
    registry.register(ToolSpec(
        name="issue_refund",
        description=("Issue a refund to the original payment method. IRREVERSIBLE: requires "
                     "human approval, and amounts over $200 are always refused in code. "
                     "Provide order_id, amount_usd, and a one-sentence reason citing policy."),
        input_schema={"type": "object", "properties": {
            "order_id": {"type": "string"},
            "amount_usd": {"type": "number", "exclusiveMinimum": 0},
            "reason": {"type": "string"},
            "approval_id": {"type": "string"},   # set by the approval path only
        }, "required": ["order_id", "amount_usd", "reason"], "additionalProperties": False},
        tier="irreversible", handler=issue_refund,
    ))
    return registry
