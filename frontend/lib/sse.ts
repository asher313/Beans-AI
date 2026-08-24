// Minimal SSE-over-fetch parser. POST /chat streams named events
// (message deltas, tool_start/tool_end, manifest, approval_required, done —
// Ch. 5 §5.5's event schema), which EventSource can't do for POST bodies,
// so we read the response stream by hand.

export type BeansEvent = { event: string; data: any };

export async function streamChat(
  apiBase: string,
  body: { message: string; user_id: string; session_id?: string },
  onEvent: (e: BeansEvent) => void,
): Promise<void> {
  const resp = await fetch(`${apiBase}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok || !resp.body) throw new Error(`backend error ${resp.status}`);

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let eventName = "";

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:") && eventName) {
        let data: any = {};
        try {
          data = JSON.parse(line.slice(5).trim() || "{}");
        } catch {
          data = {};
        }
        onEvent({ event: eventName, data });
        eventName = "";
      }
    }
  }
}
