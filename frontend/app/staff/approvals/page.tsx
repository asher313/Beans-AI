"use client";

// The staff-only approval route (Ch. 17 §17.1). The pathname is not an access
// control (Ch. 14 §14.6): every call carries the staff token, a teaching
// stand-in for authenticated staff sessions. The approver name is decided by
// the server, never sent from here.

import { useEffect, useState } from "react";
import ApprovalCard, { PendingApproval } from "../../../components/ApprovalCard";

const API = process.env.NEXT_PUBLIC_BEANS_API ?? "http://localhost:8000";
const STAFF_HEADERS = { "X-Staff-Token": process.env.NEXT_PUBLIC_BEANS_STAFF_TOKEN ?? "" };

export default function ApprovalsPage() {
  const [pending, setPending] = useState<PendingApproval[]>([]);
  const [message, setMessage] = useState<string>("");

  async function refresh() {
    try {
      const resp = await fetch(`${API}/approvals`, { headers: STAFF_HEADERS });
      setPending(await resp.json());
    } catch {
      setMessage("Backend unreachable.");
    }
  }

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 5000);
    return () => clearInterval(timer);
  }, []);

  async function decide(threadId: string, approved: boolean) {
    const resp = await fetch(`${API}/approvals/${threadId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...STAFF_HEADERS },
      body: JSON.stringify({ approved }),
    });
    const out = await resp.json();
    setMessage(resp.ok ? out.message ?? (approved ? "Approved." : "Rejected.") : `Not applied: ${out.detail ?? resp.status}`);
    refresh();
  }

  return (
    <main className="shell">
      <div className="header">
        <h1>Refund approvals</h1>
        <span>staff only</span>
      </div>
      {pending.length === 0 && <p>The queue is empty. ☀️</p>}
      {pending.map((item) => (
        <ApprovalCard key={item.thread_id} item={item} onDecide={decide} />
      ))}
      {message && <div className="notice">{message}</div>}
    </main>
  );
}
