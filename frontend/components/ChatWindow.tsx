"use client";

// The chat window (Ch. 17 §17.1): consumes the SSE stream, appending deltas to
// the growing answer bubble; renders tool events as status lines ("Checking
// your order…"); renders citations as expandable footnotes. Text is rendered
// as plain text nodes — React escapes it; no raw HTML injection surface.

import { useRef, useState } from "react";
import { streamChat } from "../lib/sse";
import Citations, { ManifestChunk } from "./Citations";
import ToolStatus from "./ToolStatus";

const API = process.env.NEXT_PUBLIC_BEANS_API ?? "http://localhost:8000";

const TOOL_LABELS: Record<string, string> = {
  get_order: "Checking your order…",
  get_subscription: "Checking your subscription…",
  check_shipping_status: "Checking with the carrier…",
  pause_subscription: "Pausing your subscription…",
  resume_subscription: "Resuming your subscription…",
  post_escalation: "Looping in the team…",
  issue_refund: "Processing the refund…",
};

type Item =
  | { kind: "user"; text: string }
  | { kind: "bot"; text: string; chunks?: ManifestChunk[] }
  | { kind: "tool"; tool: string; done: boolean }
  | { kind: "notice"; text: string };

export default function ChatWindow() {
  const [items, setItems] = useState<Item[]>([
    { kind: "bot", text: "Hi, I'm Beans! Ask me about your order, our coffees, or your subscription." },
  ]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const sessionRef = useRef<string | undefined>(undefined);

  async function send() {
    const message = input.trim();
    if (!message || busy) return;
    setInput("");
    setBusy(true);
    setItems((prev) => [...prev, { kind: "user", text: message }]);

    let botIndex = -1;
    const push = (updater: (prev: Item[]) => Item[]) => setItems(updater);

    try {
      await streamChat(
        API,
        { message, user_id: "user-priya", session_id: sessionRef.current },
        ({ event, data }) => {
          if (event === "session") sessionRef.current = data.session_id;
          else if (event === "tool_start")
            push((prev) => [...prev, { kind: "tool", tool: data.tool, done: false }]);
          else if (event === "tool_end")
            push((prev) =>
              prev.map((it) =>
                it.kind === "tool" && it.tool === data.tool ? { ...it, done: true } : it,
              ),
            );
          else if (event === "message")
            push((prev) => {
              const next = [...prev];
              if (botIndex === -1 || next[botIndex]?.kind !== "bot") {
                next.push({ kind: "bot", text: data.delta });
                botIndex = next.length - 1;
              } else {
                const bot = next[botIndex] as Extract<Item, { kind: "bot" }>;
                next[botIndex] = { ...bot, text: bot.text + data.delta };
              }
              return next;
            });
          else if (event === "manifest")
            push((prev) => {
              const next = [...prev];
              if (botIndex !== -1 && next[botIndex]?.kind === "bot") {
                const bot = next[botIndex] as Extract<Item, { kind: "bot" }>;
                next[botIndex] = { ...bot, chunks: data.chunks ?? [] };
              } else {
                next.push({ kind: "bot", text: "", chunks: data.chunks ?? [] });
                botIndex = next.length - 1;
              }
              return next;
            });
          else if (event === "approval_required")
            push((prev) => [
              ...prev,
              {
                kind: "notice",
                text: `A refund of $${Number(data.amount_usd).toFixed(2)} is waiting for a human review — we'll confirm shortly.`,
              },
            ]);
          else if (event === "error")
            push((prev) => [...prev, { kind: "notice", text: "Something went wrong — please try again." }]);
        },
      );
    } catch {
      push((prev) => [...prev, { kind: "notice", text: "Couldn't reach Beans — is the backend running?" }]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <div className="thread">
        {items.map((it, i) => {
          if (it.kind === "user") return <div key={i} className="bubble user">{it.text}</div>;
          if (it.kind === "tool")
            return <ToolStatus key={i} label={TOOL_LABELS[it.tool] ?? `Using ${it.tool}…`} done={it.done} />;
          if (it.kind === "notice") return <div key={i} className="notice">{it.text}</div>;
          return (
            <div key={i} style={{ display: "contents" }}>
              {it.text && <div className="bubble bot">{it.text}</div>}
              {it.chunks && it.chunks.length > 0 && <Citations chunks={it.chunks} />}
            </div>
          );
        })}
        {busy && <ToolStatus label="Beans is thinking…" done={false} />}
      </div>
      <div className="composer">
        <div className="inner">
          <input
            value={input}
            placeholder="Ask about your order, our coffee, or your subscription"
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && send()}
            disabled={busy}
          />
          <button onClick={send} disabled={busy || !input.trim()}>Send</button>
        </div>
      </div>
    </>
  );
}
