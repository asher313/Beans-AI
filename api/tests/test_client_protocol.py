"""Provider-adapter tests (Ch. 15 §15.13): inspect the EXACT outgoing request.

A FakeLLM that never sees an SDK request cannot catch a broken tool
transcript. These tests inject a fake provider client into the real LLM
adapter and assert on the kwargs it sends: system split out, native
assistant/tool_result pairs passed through untouched (two simultaneous calls,
an error result), legacy tool text flattened, and cost/usage captured."""
from types import SimpleNamespace

from src.graph.deps import native_transcript
from src.llm.client import LLM, ToolCallRequest


class FakeMessages:
    def __init__(self, content):
        self.calls: list[dict] = []
        self._content = content

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=self._content, stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=120, output_tokens=30))


class FakeAnthropic:
    def __init__(self, content):
        self.messages = FakeMessages(content)


def _text_block(text):
    return SimpleNamespace(type="text", text=text,
                           model_dump=lambda exclude_none=True: {"type": "text", "text": text})


def _tool_block(id_, name, inp):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=inp,
                           model_dump=lambda exclude_none=True: {"type": "tool_use", "id": id_,
                                                                  "name": name, "input": inp})


def test_system_is_split_out_and_two_tool_uses_are_returned_with_blocks():
    fake = FakeAnthropic([_text_block("Checking…"),
                          _tool_block("tu_1", "get_order", {"order_id": "ORD-10021"}),
                          _tool_block("tu_2", "check_shipping_status", {"order_id": "ORD-10021"})])
    llm = LLM(client=fake)
    resp = llm.complete("answer", [{"role": "system", "content": "You are Beans."},
                                   {"role": "user", "content": "Where is ORD-10021?"}],
                        tools=[{"name": "get_order", "description": "", "input_schema": {}}])
    sent = fake.messages.calls[0]
    assert sent["system"] == "You are Beans."
    assert sent["messages"] == [{"role": "user", "content": "Where is ORD-10021?"}]
    assert sent["tools"][0]["name"] == "get_order"
    assert [c.name for c in resp.tool_calls] == ["get_order", "check_shipping_status"]
    assert [b["type"] for b in resp.content_blocks] == ["text", "tool_use", "tool_use"]
    assert resp.input_tokens == 120 and resp.cost_usd > 0


def test_native_pairs_pass_through_untouched_including_an_error_result():
    blocks = [{"type": "tool_use", "id": "tu_1", "name": "get_order", "input": {"order_id": "ORD-10021"}},
              {"type": "tool_use", "id": "tu_2", "name": "get_order", "input": {"order_id": "ORD-10022"}}]
    state_messages = [
        {"role": "user", "content": "Show me both orders"},
        {"role": "assistant", "content": "", "blocks": blocks},
        {"role": "tool", "tool": "get_order", "tool_use_id": "tu_1", "content": '{"status": "shipped"}'},
        {"role": "tool", "tool": "get_order", "tool_use_id": "tu_2",
         "content": '"Order not found for your account — IDs look like ORD-#####."'},
    ]
    transcript = native_transcript(state_messages)
    assert [m["role"] for m in transcript] == ["assistant", "user"]
    results = transcript[1]["content"]
    assert [r["tool_use_id"] for r in results] == ["tu_1", "tu_2"]   # paired by id, in order
    assert "not found" in results[1]["content"]                       # the error is a result too

    fake = FakeAnthropic([_text_block("Here are both orders.")])
    llm = LLM(client=fake)
    llm.complete("answer", [{"role": "system", "content": "sys"},
                            {"role": "user", "content": "context + task"}] + transcript)
    sent = fake.messages.calls[0]["messages"]
    assert sent[1] == {"role": "assistant", "content": blocks}       # verbatim
    assert sent[2]["role"] == "user" and sent[2]["content"] == results


def test_dangling_tool_use_is_never_sent():
    # An assistant request whose second tool_use has no result is dropped from
    # the transcript entirely — the provider would reject a half pair.
    state_messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "blocks": [
            {"type": "tool_use", "id": "a", "name": "get_order", "input": {}},
            {"type": "tool_use", "id": "b", "name": "get_order", "input": {}}]},
        {"role": "tool", "tool": "get_order", "tool_use_id": "a", "content": "{}"},
    ]
    assert native_transcript(state_messages) == []


def test_previous_turns_native_pairs_are_not_resent():
    state_messages = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "", "blocks": [
            {"type": "tool_use", "id": "old", "name": "get_order", "input": {}}]},
        {"role": "tool", "tool": "get_order", "tool_use_id": "old", "content": "{}"},
        {"role": "assistant", "content": "answered"},
        {"role": "user", "content": "second question"},
    ]
    assert native_transcript(state_messages) == []


def test_legacy_tool_text_is_flattened_into_a_labeled_user_message():
    fake = FakeAnthropic([_text_block("ok")])
    LLM(client=fake).complete("answer", [{"role": "user", "content": "q"},
                                         {"role": "tool", "content": "shipped"}])
    sent = fake.messages.calls[0]["messages"]
    assert sent[1] == {"role": "user", "content": "[tool result]\nshipped"}


def test_tool_call_request_is_a_proposal_object():
    req = ToolCallRequest(id="x", name="issue_refund", args={"amount_usd": 5})
    assert req.name == "issue_refund" and req.args["amount_usd"] == 5
