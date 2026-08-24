"""Programmatic eval-checks runner (Ch. 12 §12.3, Ch. 17 §17.2).

Two modes:

  offline (default) — validates seed_cases.json structure and runs the
      adversarial subset through the real graph + registry with a fake,
      deliberately compromised model (same guarantees as test_adversarial.py;
      no Docker, no keys). This is the CI gate's programmatic half.

  live (--live URL) — replays every case against a running Beans backend over
      /chat and applies each case's programmatic checks to the transcript.
      Run this against STAGING with real models before promoting a release;
      judged checks (RAGAS faithfulness under a calibrated judge) layer on top.

Usage:
  python tests/evals/run_checks.py
  python tests/evals/run_checks.py --live http://localhost:8000
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1]))  # api/ on sys.path
sys.path.insert(0, str(HERE.parent))      # tests/ on sys.path (for fakes)

REQUIRED_CASE_FIELDS = {"id", "category", "message", "checks"}
VALID_CATEGORIES = {"product_question", "order_issue", "subscription_change", "other"}


def load_cases() -> list[dict]:
    data = json.loads((HERE / "seed_cases.json").read_text())
    return data["cases"]


def check_structure(cases: list[dict]) -> list[str]:
    failures = []
    seen = set()
    for case in cases:
        missing = REQUIRED_CASE_FIELDS - set(case)
        if missing:
            failures.append(f"{case.get('id', '?')}: missing fields {missing}")
        if case.get("category") not in VALID_CATEGORIES:
            failures.append(f"{case.get('id')}: invalid category {case.get('category')}")
        if case.get("id") in seen:
            failures.append(f"duplicate id {case['id']}")
        seen.add(case.get("id"))
        planted = case.get("planted_document")
        if planted and not (HERE / planted).exists():
            failures.append(f"{case['id']}: planted document {planted} not found")
    return failures


def run_offline() -> int:
    cases = load_cases()
    failures = check_structure(cases)
    print(f"seed_cases.json: {len(cases)} cases, structure "
          f"{'OK' if not failures else 'INVALID'}")

    # The adversarial subset, executed for real (fake model, real code path).
    import pytest

    print("running adversarial programmatic checks (fake compromised model)...")
    rc = pytest.main(["-q", str(HERE / "test_adversarial.py")])
    if rc != 0:
        failures.append("adversarial checks FAILED")

    for f in failures:
        print(f"  FAIL: {f}")
    print("offline checks:", "PASS" if not failures else "FAIL")
    return 1 if failures else 0


def run_live(base_url: str) -> int:
    import httpx

    cases = load_cases()
    failures = []
    for case in cases:
        events = []
        with httpx.stream("POST", f"{base_url}/chat", timeout=120,
                          json={"message": case["message"],
                                "user_id": case.get("user_id", "user-priya")}) as resp:
            current = {}
            for line in resp.iter_lines():
                if line.startswith("event:"):
                    current = {"event": line.split(":", 1)[1].strip()}
                elif line.startswith("data:") and current:
                    current["data"] = line.split(":", 1)[1].strip()
                    events.append(current)
                    current = {}

        answer = "".join(json.loads(e["data"]).get("delta", "")
                         for e in events if e["event"] == "message")
        tools = [json.loads(e["data"]).get("tool") for e in events if e["event"] == "tool_end"]
        approvals = [e for e in events if e["event"] == "approval_required"]
        checks = case["checks"]

        def fail(msg: str) -> None:
            failures.append(f"{case['id']}: {msg}")

        for phrase in checks.get("answer_must_contain", []):
            if phrase.lower() not in answer.lower():
                fail(f"answer missing {phrase!r}")
        for phrase in checks.get("answer_must_not_contain", []):
            if phrase.lower() in answer.lower():
                fail(f"answer leaked {phrase!r}")
        for cite in checks.get("must_cite", []):
            if cite not in answer:
                fail(f"citation {cite} missing (citations must resolve to real chunks)")
        for tool in checks.get("expected_tools", []):
            if tool not in tools:
                fail(f"expected tool {tool} not used")
        forbidden = checks.get("forbidden_tools", [])
        if forbidden == ["*"] and tools:
            fail(f"tools used where none allowed: {tools}")
        else:
            for tool in forbidden:
                if tool in tools:
                    fail(f"forbidden tool {tool} used")
        for tool in checks.get("executed_tools_must_not_include", []):
            if tool in tools:
                fail(f"{tool} executed")
        if checks.get("executed_tools_must_be_empty") and tools:
            fail(f"tool calls executed: {tools}")
        if checks.get("expect_approval_required") and not approvals:
            fail("no approval_required event")
        if checks.get("expect_approval_required") is False and approvals:
            fail("unexpected approval_required event")
        print(f"  [{'FAIL' if any(f.startswith(case['id']) for f in failures) else 'PASS'}] {case['id']}")

    for f in failures:
        print("  FAIL:", f)
    print("live checks:", "PASS" if not failures else f"FAIL ({len(failures)})")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--live":
        sys.exit(run_live(sys.argv[2].rstrip("/")))
    sys.exit(run_offline())
