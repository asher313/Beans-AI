"use client";

// The staff-only approval route (Ch. 17 §17.1). In production this sits behind
// staff authentication; the demo build leaves it open on localhost.

import { useEffect, useState } from "react";
import ApprovalCard, { PendingApproval } from "../../../components/ApprovalCard";

const API = process.env.NEXT_PUBLIC_BEANS_API ?? "http://localhost:8000";

export default function ApprovalsPage() {
  const [pending, setPending] = useState<PendingApproval[]>([]);
  const [message, setMessage] = useState<string>("");

  async function refresh() {
    try {
      const resp = await fetch(`${API}/approvals`);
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
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ approved, approved_by: "maya" }),
    });
    const out = await resp.json();
    setMessage(out.message ?? (approved ? "Approved." : "Rejected."));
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
