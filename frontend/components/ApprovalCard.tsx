"use client";

// The HITL surface (Ch. 5 §5.5): states exactly what the agent wants to do,
// with Approve/Reject wired to resume the paused run. The consequences execute
// on the BACKEND — these buttons only send the human's decision.

export type PendingApproval = {
  thread_id: string;
  order_id?: string;
  amount_usd?: number;
  reason?: string;
  user_id?: string;
};

export default function ApprovalCard({
  item,
  onDecide,
}: {
  item: PendingApproval;
  onDecide: (threadId: string, approved: boolean) => void;
}) {
  return (
    <div className="approval-card">
      <h3>
        Refund ${Number(item.amount_usd ?? 0).toFixed(2)} — {item.order_id ?? "unknown order"}
      </h3>
      <div className="reason">
        Customer: {item.user_id ?? "?"} · Reason: {item.reason || "(none given)"}
      </div>
      <div className="actions">
        <button className="approve" onClick={() => onDecide(item.thread_id, true)}>
          Approve
        </button>
        <button className="reject" onClick={() => onDecide(item.thread_id, false)}>
          Reject
        </button>
      </div>
    </div>
  );
}
