"""The staff app — the afternoon version (Ch. 17 §17.1).

Streamlit for Maya's team: a chat pane calling the backend, a sidebar showing
each reply's citations and manifest summary (turning the staff into live
evaluators), and the refund-approval queue reading pending interrupts and
resuming graph threads on Approve/Reject.

Run:  python -m streamlit run ops/staff_app.py --server.address 127.0.0.1
      (backend on BEANS_API_URL, default :8000; staff token from BEANS_STAFF_TOKEN)
"""
from __future__ import annotations

import json
import os

import httpx
import streamlit as st

API = os.environ.get("BEANS_API_URL", "http://localhost:8000")
# The staff token is a teaching stand-in for verified staff identity (Ch. 16 §16.7).
STAFF_HEADERS = {"X-Staff-Token": os.environ.get("BEANS_STAFF_TOKEN", "dev-staff-token")}

st.set_page_config(page_title="Beans — Staff", page_icon="☕")
st.title("Beans — Sunrise Coffee (staff)")

if "history" not in st.session_state:
    st.session_state.history = []      # [(role, text)]
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "last_manifest" not in st.session_state:
    st.session_state.last_manifest = None
if "last_tools" not in st.session_state:
    st.session_state.last_tools = []


def stream_chat(message: str, user_id: str) -> str:
    """POST /chat and fold the SSE events into an answer + sidebar state."""
    answer = ""
    st.session_state.last_tools = []
    payload = {"message": message, "user_id": user_id}
    if st.session_state.session_id:
        payload["session_id"] = st.session_state.session_id
    with httpx.stream("POST", f"{API}/chat", json=payload, timeout=120) as resp:
        event = None
        for line in resp.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event:
                data = json.loads(line.split(":", 1)[1].strip() or "{}")
                if event == "session":
                    st.session_state.session_id = data.get("session_id")
                elif event == "message":
                    answer += data.get("delta", "")
                elif event == "tool_end":
                    st.session_state.last_tools.append(data.get("tool"))
                elif event == "manifest":
                    st.session_state.last_manifest = data
                elif event == "approval_required":
                    answer += ("\n\n*(A refund is waiting for approval — see the "
                               "Approvals queue in the sidebar.)*")
                event = None
    return answer or "(no reply)"


# ---------------- sidebar: manifest, citations, approval queue -------------
with st.sidebar:
    st.subheader("Acting as")
    user_id = st.selectbox("Customer", ["user-priya", "user-marcus"])

    st.divider()
    st.subheader("Refund approvals")
    try:
        r = httpx.get(f"{API}/approvals", headers=STAFF_HEADERS, timeout=10)
        pending = r.json() if r.status_code == 200 else []
        if r.status_code != 200:
            st.caption(f"approvals unavailable: {r.status_code}")
    except Exception:
        pending = []
        st.caption("backend unreachable")
    if not pending:
        st.caption("Queue is empty.")
    for item in pending:
        with st.container(border=True):
            st.markdown(
                f"**Refund ${item.get('amount_usd', 0):.2f}** — "
                f"{item.get('order_id')}\n\n_{item.get('reason', '')}_"
            )
            col_a, col_b = st.columns(2)
            decided = None
            if col_a.button("Approve", key=f"a-{item['thread_id']}", type="primary"):
                decided = True
            if col_b.button("Reject", key=f"r-{item['thread_id']}"):
                decided = False
            if decided is not None:
                # The resume path: the human's decision resumes the exact
                # paused run (Ch. 6 interrupts). Only this path can approve.
                out = httpx.post(f"{API}/approvals/{item['thread_id']}",
                                 json={"approved": decided}, headers=STAFF_HEADERS,
                                 timeout=60).json()
                st.session_state.history.append(("assistant", out.get("message", "")))
                st.rerun()

    st.divider()
    st.subheader("Last reply — manifest")
    manifest = st.session_state.last_manifest
    if manifest:
        st.caption(f"prompt: {manifest['prompt']['name']} v{manifest['prompt']['version']} · "
                   f"node: {manifest['node']}")
        st.caption(f"budget spent: {manifest['budget']['spent']}")
        if manifest.get("dropped", {}).get("chunks"):
            st.caption(f"dropped chunks: {manifest['dropped']['chunks']}")
        st.markdown("**Citations (retrieved chunks)**")
        for chunk in manifest.get("chunks", []):
            with st.expander(f"{chunk['source']}  ·  score {chunk['score']}"):
                st.write(f"chunk id: `{chunk['id']}`")
    else:
        st.caption("Ask a product question to see citations + manifest.")
    if st.session_state.last_tools:
        st.caption("tools used: " + ", ".join(map(str, st.session_state.last_tools)))

# ---------------- chat pane ------------------------------------------------
for role, text in st.session_state.history:
    st.chat_message(role).write(text)

if prompt := st.chat_input("Ask Beans anything about orders, coffee, or subscriptions"):
    st.chat_message("user").write(prompt)
    st.session_state.history.append(("user", prompt))
    with st.chat_message("assistant"):
        with st.spinner("Beans is thinking..."):
            reply = stream_chat(prompt, user_id)
        st.write(reply)
    st.session_state.history.append(("assistant", reply))
