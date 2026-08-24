"""The ingestion pipeline as a queue-driven worker (Ch. 8 §8.3, Ch. 16 §16.1).

Per document: parse to clean text (markdown with frontmatter, or PDF via
pypdf) -> split on headings into ~500-token chunks with ~12% overlap, never
mid-sentence -> attach metadata (source, section path, and the all-important
acl tag) -> embed each chunk (Redis-cached by text fingerprint) -> upsert
keyed by content hash so re-ingestion updates instead of duplicating.

Run the worker:   python -m src.rag.ingest worker
Enqueue a folder: python -m src.rag.ingest enqueue data/documents
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

TARGET_CHUNK_TOKENS = 500
OVERLAP_FRACTION = 0.12
QUEUE_KEY = "beans:ingest:queue"


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Extract a simple YAML-ish frontmatter block (key: value lines)."""
    meta: dict = {}
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            for line in text[3:end].strip().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            text = text[end + 4:]
    return meta, text.lstrip("\n")


def parse_document(path: Path) -> tuple[dict, str]:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # PDFs corrupt silently — inspect output on
        # your ugliest ten documents before trusting the parser (Ch. 8 §8.3).
        reader = PdfReader(str(path))
        return {}, "\n\n".join(page.extract_text() or "" for page in reader.pages)
    meta, body = parse_frontmatter(path.read_text(encoding="utf-8"))
    return meta, body


# --------------------------------------------------------------------------
# Chunking: structure-aware, heading-split, sentence-safe, with overlap
# --------------------------------------------------------------------------
def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def chunk_markdown(body: str, doc_title: str) -> list[dict]:
    """Split along headings; pack sections into ~500-token chunks; overlap
    neighbors ~12% so ideas straddling a boundary survive (Ch. 8 §8.3)."""
    sections: list[tuple[str, str]] = []  # (section_path, text)
    path_parts: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            sections.append((" > ".join([doc_title] + path_parts), "\n".join(current).strip()))
            current.clear()

    for line in body.splitlines():
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            flush()
            depth = len(m.group(1))
            path_parts = path_parts[: depth - 1] + [m.group(2).strip()]
        else:
            current.append(line)
    flush()

    chunks: list[dict] = []
    for section_path, text in sections:
        if not text:
            continue
        sentences = _split_sentences(text)
        buf: list[str] = []
        for sentence in sentences:
            buf.append(sentence)
            if _estimate_tokens(" ".join(buf)) >= TARGET_CHUNK_TOKENS:
                chunk_text = " ".join(buf)
                chunks.append({"section_path": section_path, "text": chunk_text})
                # carry the tail forward as overlap — never split mid-sentence
                keep = max(1, int(len(buf) * OVERLAP_FRACTION))
                buf = buf[-keep:]
        if buf:
            leftover = " ".join(buf)
            if chunks and chunks[-1]["section_path"] == section_path and _estimate_tokens(leftover) < 40:
                chunks[-1]["text"] += " " + leftover
            else:
                chunks.append({"section_path": section_path, "text": leftover})

    # Prepend a one-line situating note — measurably improves retrieval of
    # ambiguous passages (Ch. 8 §8.3 "enrich").
    for c in chunks:
        c["text"] = f"From: {c['section_path']}\n{c['text']}"
    return chunks


# --------------------------------------------------------------------------
# The worker
# --------------------------------------------------------------------------
def process_document(path: Path, session, redis_client=None) -> int:
    from sqlalchemy import select

    from ..db.models import Chunk, Document
    from .embed import embed_text

    meta, body = parse_document(path)
    acl = meta.get("acl", "public")
    title = meta.get("title", path.stem)
    sha = hashlib.sha256(body.encode("utf-8")).hexdigest()

    doc = session.execute(
        select(Document).where(Document.source_uri == path.name)
    ).scalar_one_or_none()
    if doc is not None and doc.sha256 == sha and doc.status == "ingested":
        return 0  # unchanged — content-hash keying makes re-runs idempotent
    if doc is None:
        doc = Document(source_uri=path.name, sha256=sha, acl=acl, status="pending")
        session.add(doc)
        session.flush()
    else:
        doc.sha256, doc.acl, doc.status = sha, acl, "pending"
        session.query(Chunk).filter(Chunk.document_id == doc.id).delete()

    count = 0
    for chunk in chunk_markdown(body, title):
        vector = embed_text(chunk["text"], redis_client)
        session.add(Chunk(document_id=doc.id, section_path=chunk["section_path"],
                          text=chunk["text"], embedding=vector))
        count += 1
    doc.status = "ingested"
    return count


def enqueue_directory(redis_client, directory: str | Path) -> int:
    paths = sorted(p for p in Path(directory).glob("*") if p.suffix.lower() in (".md", ".pdf"))
    for p in paths:
        redis_client.rpush(QUEUE_KEY, json.dumps({"path": str(p)}))
    return len(paths)


def run_worker() -> None:
    """Blocking queue consumer: jobs on, worker grinds — the request/worker
    split that keeps slow work off the user's request path (Ch. 11 §11.3)."""
    import redis

    from ..config import settings
    from ..db.session import db_session

    r = redis.Redis.from_url(settings.redis_url)
    print(f"[ingest] worker listening on {QUEUE_KEY}", flush=True)
    while True:
        _, raw = r.blpop(QUEUE_KEY)
        job = json.loads(raw)
        path = Path(job["path"])
        try:
            with db_session() as s:
                n = process_document(path, s, r)
            print(f"[ingest] {path.name}: {n} chunks", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[ingest] FAILED {path.name}: {e}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "enqueue":
        import redis

        from ..config import settings

        r = redis.Redis.from_url(settings.redis_url)
        n = enqueue_directory(r, sys.argv[2] if len(sys.argv) > 2 else "data/documents")
        print(f"enqueued {n} documents")
    else:
        run_worker()
