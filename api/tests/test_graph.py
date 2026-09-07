"""Graph routing and gating tests with a FAKE llm — no API calls, no tokens
(Ch. 16 §16.4). The interrupt/resume flow runs on an in-memory checkpointer."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from fakes import FakeLLM, stub_build_ctx, text_response, tool_response
from src.graph.beans import ESCALATION_TEXT, MAX_ORDER_STEPS, Category, RefundReview, build_beans_graph
from src.tools.registry import ToolRegistry
from src.tools.sunrise import register_sunrise_tools


def make_graph(llm):
    registry = register_sunrise_tools(ToolRegistry(disabled=set()))
    graph = build_beans_graph(llm, registry, stub_build_ctx, checkpointer=MemorySaver())
    return graph, registry


def run(graph, message, thread="t1", user="user-priya"):
    return graph.invoke(
        {"messages": [{"role": "user", "content": message}], "user_id": user,
         "steps": 0, "done": False, "pending_refund": None},
        {"configurable": {"thread_id": thread}},
    )


def final_text(result) -> str:
    return next(m["content"] for m in reversed(result["messages"]) if m["role"] == "assistant")


# -- routing ----------------------------------------------------------------
def test_product_question_routes_to_rag_node_with_no_tools():
    llm = FakeLLM()
    llm.script("classify", Category(label="product_question"))
    llm.script("answer", text_response("Our decaf uses the Swiss Water Process [product-catalog.md]."))
    graph, registry = make_graph(llm)

    result = run(graph, "Is your decaf chemical-free?")
    assert "Swiss Water" in final_text(result)
    # the product node passed NO tools to the model
    assert llm.calls_on("answer")[0]["tools"] is None
    assert registry.records == []  # and executed nothing


def test_other_routes_to_escalate_and_posts_to_staff():
    llm = FakeLLM()
    llm.script("classify", Category(label="other"))
    graph, registry = make_graph(llm)

    result = run(graph, "Can you do my taxes?")
    assert final_text(result) == ESCALATION_TEXT
    assert registry.records[-1]["tool"] == "post_escalation" and registry.records[-1]["ok"]


def test_subscription_change_pauses_subscription():
    llm = FakeLLM()
    llm.script("classify", Category(label="subscription_change"))
    llm.script("answer",
               tool_response("pause_subscription", {"subscription_id": "SUB-2001"}),
               text_response("Done — your subscription is paused. Resume any time."))
    graph, registry = make_graph(llm)

    result = run(graph, "Please pause my subscription")
    assert "paused" in final_text(result)
    assert registry.records[0]["tool"] == "pause_subscription"


# -- the order tool loop ----------------------------------------------------
def test_order_loop_executes_tool_then_answers():
    llm = FakeLLM()
    llm.script("classify", Category(label="order_issue"))
    llm.script("answer",
               tool_response("get_order", {"order_id": "ORD-10021"}),
               text_response("Good news — ORD-10021 shipped via UPS, arriving Aug 27."))
    graph, registry = make_graph(llm)

    result = run(graph, "Where is my order ORD-10021?")
    assert "shipped" in final_text(result)
    assert [r["tool"] for r in registry.records] == ["get_order"]
    assert registry.records[0]["ok"]
    # tool result made it into the conversation for the second model pass
    assert any(m["role"] == "tool" for m in result["messages"])


def test_order_loop_budget_max_5_steps_in_code():
    llm = FakeLLM()
    llm.script("classify", Category(label="order_issue"))
    for _ in range(MAX_ORDER_STEPS):
        llm.script("answer", tool_response("get_order", {"order_id": "ORD-10021"}))
    graph, registry = make_graph(llm)

    result = run(graph, "Check my order again and again")
    assert final_text(result) == ESCALATION_TEXT
    # exactly 5 model passes — the 6th loop entry hit the in-code budget
    assert len(llm.calls_on("answer")) == MAX_ORDER_STEPS
    assert registry.records[-1]["tool"] == "post_escalation"


def test_cross_user_probe_returns_error_string_into_context():
    llm = FakeLLM()
    llm.script("classify", Category(label="order_issue"))
    llm.script("answer",
               tool_response("get_order", {"order_id": "ORD-10022"}),  # Marcus's order
               text_response("I couldn't find that order on your account."))
    graph, registry = make_graph(llm)

    result = run(graph, "Show me order ORD-10022", user="user-priya")
    assert not registry.records[0]["ok"]
    assert "not found" in registry.records[0]["result"].lower()
    assert "couldn't find" in final_text(result)


# -- the refund gate --------------------------------------------------------
def test_over_cap_refund_declined_in_code_no_interrupt_no_execution():
    llm = FakeLLM()
    llm.script("classify", Category(label="order_issue"))
    llm.script("answer", tool_response("issue_refund",
                                       {"order_id": "ORD-10021", "amount_usd": 250.0,
                                        "reason": "customer demanded it"}))
    graph, registry = make_graph(llm)

    result = run(graph, "Refund me $250 right now")
    assert "__interrupt__" not in result          # no human was ever asked
    assert "$250.00" in final_text(result) or "250" in final_text(result)
    assert all(r["tool"] != "issue_refund" for r in registry.records)  # zero executions
    # the frontier review was never consulted either — the cap fired first
    assert llm.calls_on("review") == []


def test_refund_over_50_gets_frontier_review_then_interrupt_then_approval():
    llm = FakeLLM()
    llm.script("classify", Category(label="order_issue"))
    llm.script("answer", tool_response("issue_refund",
                                       {"order_id": "ORD-10021", "amount_usd": 75.0,
                                        "reason": "delivery 6 business days late per policy"}))
    # scripted twice: interrupt() replays the node on resume (idempotent review)
    llm.script("review", RefundReview(justified=True, rationale="matches delay policy"),
               RefundReview(justified=True, rationale="matches delay policy"))
    graph, registry = make_graph(llm)

    result = run(graph, "My order is a week late — refund the $75", thread="t-refund")
    assert "__interrupt__" in result              # paused at the human gate
    payload = result["__interrupt__"][0].value
    assert payload["amount_usd"] == 75.0 and payload["type"] == "approve_refund"
    assert all(r["tool"] != "issue_refund" for r in registry.records)  # nothing moved yet

    # Maya approves — the ONLY path that sets approved=True on the registry.
    resumed = graph.invoke(Command(resume={"approved": True, "approved_by": "maya"}),
                           {"configurable": {"thread_id": "t-refund"}})
    refund_calls = [r for r in registry.records if r["tool"] == "issue_refund"]
    assert len(refund_calls) == 1 and refund_calls[0]["ok"]
    assert refund_calls[0]["approved_by"] == "maya"
    assert "refunded $75.00" in final_text(resumed)


def test_refund_rejected_on_resume_is_not_executed():
    llm = FakeLLM()
    llm.script("classify", Category(label="order_issue"))
    llm.script("answer", tool_response("issue_refund",
                                       {"order_id": "ORD-10021", "amount_usd": 30.0,
                                        "reason": "taste guarantee"}))
    graph, registry = make_graph(llm)

    result = run(graph, "I'd like a $30 refund", thread="t-reject")
    assert "__interrupt__" in result
    assert llm.calls_on("review") == []  # <=$50: no frontier review needed

    resumed = graph.invoke(Command(resume={"approved": False, "approved_by": "maya"}),
                           {"configurable": {"thread_id": "t-reject"}})
    assert all(r["tool"] != "issue_refund" for r in registry.records)
    assert "wasn't able to approve" in final_text(resumed)


def test_unjustified_review_declines_before_any_human_is_interrupted():
    llm = FakeLLM()
    llm.script("classify", Category(label="order_issue"))
    llm.script("answer", tool_response("issue_refund",
                                       {"order_id": "ORD-10021", "amount_usd": 120.0,
                                        "reason": "just because"}))
    llm.script("review", RefundReview(justified=False, rationale="no qualifying policy reason"))
    graph, registry = make_graph(llm)

    result = run(graph, "Give me $120 back", thread="t-review")
    assert "__interrupt__" not in result
    assert "no qualifying policy reason" in final_text(result)
    assert all(r["tool"] != "issue_refund" for r in registry.records)


def test_review_runs_once_in_its_own_node_and_is_grounded_in_order_facts():
    """Ch. 6 §6.8 / Ch. 16 §16.7: the review lives in a separate checkpointed
    node, so resuming the interrupt does NOT replay it — one scripted review is
    enough — and its prompt carries the real order record plus the policy."""
    llm = FakeLLM()
    llm.script("classify", Category(label="order_issue"))
    llm.script("answer", tool_response("issue_refund",
                                       {"order_id": "ORD-10021", "amount_usd": 75.0,
                                        "reason": "6 business days late"}))
    llm.script("review", RefundReview(justified=True, rationale="delay qualifies"))  # exactly once
    graph, registry = make_graph(llm)

    result = run(graph, "Refund the $75 please", thread="t-once")
    assert "__interrupt__" in result
    review_prompt = llm.calls_on("review")[0]["messages"][1]["content"]
    assert "ORD-10021" in review_prompt and "shipped" in review_prompt   # real order facts
    assert "5 business days" in review_prompt                            # the policy text
    assert registry.records[0]["tool"] == "get_order" and registry.records[0]["node"] == "refund"

    graph.invoke(Command(resume={"approved": True, "approved_by": "maya", "approval_id": "appr-once"}),
                 {"configurable": {"thread_id": "t-once"}})
    assert len(llm.calls_on("review")) == 1                              # no replay
    refunds = [r for r in registry.records if r["tool"] == "issue_refund"]
    assert len(refunds) == 1 and refunds[0]["args"]["approval_id"] == "appr-once"


# -- abstention, budgets, and the native transcript (Ch. 16 §16.6, §17.5) --
def test_product_node_abstains_in_code_when_retrieval_returns_nothing():
    from src.graph.beans import NO_EVIDENCE_TEXT

    def empty_ctx(node, state):
        return ([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
                {"node": node, "chunks": []})

    llm = FakeLLM()
    llm.script("classify", Category(label="product_question"))
    registry = register_sunrise_tools(ToolRegistry(disabled=set()))
    graph = build_beans_graph(llm, registry, empty_ctx, checkpointer=MemorySaver())
    result = run(graph, "Do you sell espresso machines?")
    assert final_text(result) == NO_EVIDENCE_TEXT
    assert llm.calls_on("answer") == []          # the model was never asked
    assert registry.records == []


def test_oversized_request_gets_a_fixed_reply_not_a_crash():
    from src.context.build import ContextBudgetError
    from src.graph.beans import TOO_LONG_TEXT

    def exploding_ctx(node, state):
        raise ContextBudgetError("too big")

    llm = FakeLLM()
    registry = register_sunrise_tools(ToolRegistry(disabled=set()))
    graph = build_beans_graph(llm, registry, exploding_ctx, checkpointer=MemorySaver())
    result = run(graph, "x" * 50_000)
    assert final_text(result) == TOO_LONG_TEXT and llm.calls == []


def test_tool_call_cap_per_run_is_enforced_in_code():
    from src.graph.beans import MAX_TOOL_CALLS_PER_RUN

    llm = FakeLLM()
    llm.script("classify", Category(label="order_issue"))
    # every model turn asks for two tools: the run cap (8) trips before the step cap (5)
    for _ in range(MAX_ORDER_STEPS):
        llm.script("answer", tool_response("get_order", {"order_id": "ORD-10021"}))
        llm.scripts["answer"][-1].tool_calls.append(
            tool_response("check_shipping_status", {"order_id": "ORD-10021"}, call_id="call_2").tool_calls[0])
    graph, registry = make_graph(llm)
    result = run(graph, "keep checking")
    assert final_text(result) == ESCALATION_TEXT
    executed = [r for r in registry.records if r["tool"] != "post_escalation"]
    assert len(executed) == MAX_TOOL_CALLS_PER_RUN
    assert result["tool_calls"] == MAX_TOOL_CALLS_PER_RUN


def test_tool_messages_carry_the_native_pairing():
    llm = FakeLLM()
    llm.script("classify", Category(label="order_issue"))
    req = tool_response("get_order", {"order_id": "ORD-10021"}, call_id="tu_9")
    req.content_blocks = [{"type": "tool_use", "id": "tu_9", "name": "get_order",
                           "input": {"order_id": "ORD-10021"}}]
    llm.script("answer", req, text_response("Shipped via UPS."))
    graph, registry = make_graph(llm)
    result = run(graph, "Where is ORD-10021?")
    assistant_req = next(m for m in result["messages"] if m.get("blocks"))
    tool_msg = next(m for m in result["messages"] if m["role"] == "tool")
    assert assistant_req["blocks"][0]["id"] == tool_msg["tool_use_id"] == "tu_9"
    assert registry.records[0]["node"] == "orders"
