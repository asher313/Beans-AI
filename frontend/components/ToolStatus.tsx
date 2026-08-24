// Status line for agent activity — silence reads as failure (Ch. 5 §5.5).
export default function ToolStatus({ label, done }: { label: string; done: boolean }) {
  return (
    <div className={`tool-status${done ? " done" : ""}`}>
      <span className="dot" />
      <span>{done ? label.replace(/…$/, " — done") : label}</span>
    </div>
  );
}
