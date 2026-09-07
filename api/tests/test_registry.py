"""Tool registry tests (Ch. 9 §9.4): the seven checks, the kill switch, and
the refund cap — the tools layer's entire contract, proven."""
import time

import src.tools.sunrise as sunrise
from src.tools.registry import NODE_TOOLS, ToolRegistry, ToolSpec, UserContext
from src.tools.sunrise import REFUND_CAP_USD, register_sunrise_tools

PRIYA = UserContext(user_id="user-priya")
MARCUS = UserContext(user_id="user-marcus")


def make_registry(**kw) -> ToolRegistry:
    return register_sunrise_tools(ToolRegistry(disabled=set(), **kw))


# -- 1. validation ----------------------------------------------------------
def test_invalid_args_return_informative_string_not_exception():
    reg = make_registry()
    result = reg.execute("get_order", {"wrong_field": "x"}, ctx=PRIYA)
    assert isinstance(result, str) and "Invalid arguments for get_order" in result


def test_unknown_tool_is_an_error_string():
    reg = make_registry()
    result = reg.execute("format_disk", {}, ctx=PRIYA)
    assert isinstance(result, str) and "Unknown tool" in result


# -- 2. authorization -------------------------------------------------------
def test_no_user_context_no_tool():
    reg = make_registry()
    result = reg.execute("get_order", {"order_id": "ORD-10021"}, ctx=None)
    assert isinstance(result, str) and "no authenticated user" in result.lower()


def test_user_cannot_read_another_users_order():
    # The confused-deputy bound (Ch. 14 Principle Two): Marcus's session can
    # only touch Marcus's records — and gets the same message as "not found",
    # so existence doesn't leak.
    reg = make_registry()
    result = reg.execute("get_order", {"order_id": "ORD-10021"}, ctx=MARCUS)
    assert isinstance(result, str) and "not found" in result.lower()
    own = reg.execute("get_order", {"order_id": "ORD-10022"}, ctx=MARCUS)
    assert isinstance(own, dict) and own["order_id"] == "ORD-10022"


# -- 3. tier gating ---------------------------------------------------------
def test_irreversible_requires_approved_flag():
    reg = make_registry()
    result = reg.execute("issue_refund",
                         {"order_id": "ORD-10021", "amount_usd": 10.0, "reason": "late"},
                         ctx=PRIYA)  # approved defaults to False
    assert isinstance(result, str) and "requires human approval" in result
    assert sunrise.REFUNDS == [] or all(r["order_id"] != "ORD-10021" or r["amount_usd"] != 10.0
                                        for r in sunrise.REFUNDS)


def test_read_and_reversible_proceed_without_approval():
    reg = make_registry()
    assert isinstance(reg.execute("get_subscription", {"subscription_id": "SUB-2001"}, ctx=PRIYA), dict)
    paused = reg.execute("pause_subscription", {"subscription_id": "SUB-2001"}, ctx=PRIYA)
    assert paused["status"] == "paused"
    resumed = reg.execute("resume_subscription", {"subscription_id": "SUB-2001"}, ctx=PRIYA)
    assert resumed["status"] == "active"


# -- the refund cap: code, not prompts (Ch. 14 Principle One) ---------------
def test_refund_cap_enforced_in_code_even_when_approved():
    # Even a HUMAN-approved over-cap refund is refused: the cap is not a
    # prompt rule, and not even the approval flow can exceed it.
    reg = make_registry()
    result = reg.execute("issue_refund",
                         {"order_id": "ORD-10021", "amount_usd": REFUND_CAP_USD + 50, "reason": "big"},
                         ctx=PRIYA, approved=True, approved_by="maya")
    assert isinstance(result, str) and "REFUSED" in result and "$200" in result
    assert all(r["amount_usd"] <= REFUND_CAP_USD for r in sunrise.REFUNDS)


def test_approved_under_cap_refund_executes_and_records_approver():
    reg = make_registry()
    result = reg.execute("issue_refund",
                         {"order_id": "ORD-10035", "amount_usd": 21.0, "reason": "arrived damaged"},
                         ctx=PRIYA, approved=True, approved_by="maya")
    assert isinstance(result, dict) and result["status"] == "issued"
    record = reg.records[-1]
    assert record["approved_by"] == "maya" and record["tier"] == "irreversible"


# -- 4. timeout -------------------------------------------------------------
def test_hung_tool_times_out_into_error_string():
    reg = ToolRegistry(disabled=set())
    reg.register(ToolSpec(name="slow", description="sleeps", tier="read",
                          input_schema={"type": "object"}, timeout_s=0.05,
                          handler=lambda a, c: time.sleep(0.5)))
    result = reg.execute("slow", {}, ctx=PRIYA)
    assert isinstance(result, str) and "timed out" in result


# -- 5. errors as information ----------------------------------------------
def test_handler_exception_becomes_string_not_crash():
    reg = ToolRegistry(disabled=set())

    def boom(args, ctx):
        raise RuntimeError("backend down")

    reg.register(ToolSpec(name="boom", description="", tier="read",
                          input_schema={"type": "object"}, handler=boom))
    result = reg.execute("boom", {}, ctx=PRIYA)
    assert isinstance(result, str) and "backend down" in result


# -- 6. everything recorded -------------------------------------------------
def test_every_call_recorded_including_refusals():
    reg = make_registry()
    reg.execute("get_order", {"order_id": "ORD-10021"}, ctx=PRIYA)
    reg.execute("get_order", {"bad": 1}, ctx=PRIYA)
    assert len(reg.records) == 2
    ok, bad = reg.records
    assert ok["tool"] == "get_order" and ok["ok"] and ok["latency_ms"] >= 0
    assert not bad["ok"]


# -- 7. trimming ------------------------------------------------------------
def test_results_trimmed_to_needed_fields():
    reg = make_registry()
    result = reg.execute("get_order", {"order_id": "ORD-10021"}, ctx=PRIYA)
    assert "user_id" not in result and "tracking" not in result  # trimmed out
    assert {"order_id", "status", "items"} <= set(result)


# -- kill switch ------------------------------------------------------------
def test_kill_switch_disables_a_single_tool():
    reg = make_registry()
    reg.disabled.add("issue_refund")
    result = reg.execute("issue_refund",
                         {"order_id": "ORD-10021", "amount_usd": 5.0, "reason": "x"},
                         ctx=PRIYA, approved=True, approved_by="maya")
    assert isinstance(result, str) and "disabled" in result
    # other tools unaffected
    assert isinstance(reg.execute("get_order", {"order_id": "ORD-10021"}, ctx=PRIYA), dict)


# -- node scoping -----------------------------------------------------------
def test_schemas_scoped_per_node():
    reg = make_registry()
    assert reg.schemas(node="product") == []  # the product node gets NOTHING
    order_tools = {t["name"] for t in reg.schemas(node="orders")}
    assert order_tools == set(NODE_TOOLS["orders"])
    assert len(reg.schemas()) == 7  # unscoped: the full sunrise toolset


def test_execution_time_allowlist_refuses_tools_outside_the_node():
    """Ch. 14 §14.6: omitting a schema is exposure control; THIS is enforcement.
    A model that somehow emits pause_subscription inside the orders step is
    refused by code, and the product step can execute nothing at all."""
    reg = make_registry()
    refused = reg.execute("pause_subscription", {"subscription_id": "SUB-2001"},
                          ctx=PRIYA, node="orders")
    assert isinstance(refused, str) and "not permitted" in refused
    assert reg.records[-1]["node"] == "orders" and not reg.records[-1]["ok"]
    nothing = reg.execute("get_order", {"order_id": "ORD-10021"}, ctx=PRIYA, node="product")
    assert isinstance(nothing, str) and "not permitted" in nothing
    allowed = reg.execute("get_order", {"order_id": "ORD-10021"}, ctx=PRIYA, node="orders")
    assert isinstance(allowed, dict)


# -- money: remaining balance + idempotency (Ch. 9 §9.5, Ch. 16 §16.7) ------
def test_repeated_partial_refunds_cannot_exceed_the_order_total():
    """The review's probe: two approved $100 refunds against one $111 order.
    The second must be refused at execution time, whatever was approved."""
    sunrise.REFUNDS.clear()
    sunrise.ORDERS["ORD-10021"]["refund_state"] = "none"
    reg = make_registry()
    first = reg.execute("issue_refund", {"order_id": "ORD-10021", "amount_usd": 100.0,
                                         "reason": "late"}, ctx=PRIYA, approved=True, approved_by="maya")
    assert isinstance(first, dict) and first["status"] == "issued"
    second = reg.execute("issue_refund", {"order_id": "ORD-10021", "amount_usd": 100.0,
                                          "reason": "late again"}, ctx=PRIYA, approved=True, approved_by="maya")
    assert isinstance(second, str) and "remaining refundable balance" in second
    assert sunrise.refunded_cents("ORD-10021") == 10000
    sunrise.REFUNDS.clear()
    sunrise.ORDERS["ORD-10021"]["refund_state"] = "none"


def test_same_approval_id_never_pays_twice():
    sunrise.REFUNDS.clear()
    reg = make_registry()
    args = {"order_id": "ORD-10035", "amount_usd": 10.0, "reason": "damaged", "approval_id": "appr-1"}
    a = reg.execute("issue_refund", dict(args), ctx=PRIYA, approved=True, approved_by="maya")
    b = reg.execute("issue_refund", dict(args), ctx=PRIYA, approved=True, approved_by="maya")
    assert a["refund_id"] == b["refund_id"]           # the replay recovered the first outcome
    assert sunrise.refunded_cents("ORD-10035") == 1000
    sunrise.REFUNDS.clear()
    sunrise.ORDERS["ORD-10035"]["refund_state"] = "none"


# -- timeout (check 4) -------------------------------------------------------
def test_hung_tool_times_out_without_hanging_the_agent():
    """Check 4 for real: a handler that never returns must not block the loop —
    execute() must come back promptly with an informative timeout string."""
    import time as _time

    from src.tools.registry import ToolSpec

    reg = make_registry()
    reg.register(ToolSpec(
        name="hung_tool", description="test-only: sleeps past its timeout",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        tier="read", handler=lambda a, c: _time.sleep(1.0), timeout_s=0.1,
    ))
    t0 = _time.time()
    result = reg.execute("hung_tool", {}, ctx=PRIYA)
    elapsed = _time.time() - t0
    assert isinstance(result, str) and "timed out" in result
    assert elapsed < 0.9  # returned at the timeout, not after the handler finished
