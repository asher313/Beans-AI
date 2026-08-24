// Expandable citations — the strongest trust signal an AI product can offer
// (Ch. 5 §5.5). Chunks come from the reply's context manifest.
export type ManifestChunk = { id: string; source: string; score: number };

export default function Citations({ chunks }: { chunks: ManifestChunk[] }) {
  return (
    <div className="citations">
      <details>
        <summary>Sources ({chunks.length})</summary>
        {chunks.map((c) => (
          <div key={c.id} className="chunk">
            <strong>{c.source}</strong> · relevance {c.score.toFixed(2)} · chunk {c.id.slice(0, 8)}
          </div>
        ))}
      </details>
    </div>
  );
}
