"""The ingestion pipeline as a queue-driven worker (Ch. 8 §8.3, Ch. 16 §16.1).

Per document: parse to clean text (markdown with frontmatter, or PDF via
pypdf) -> split on headings into roughly 500-token chunks with sentence-based
overlap, never mid-sentence -> attach metadata (source, section path, and the
all-important acl tag) -> embed each chunk (Redis-cached per embedding space)
-> upsert keyed by a document FINGERPRINT so re-ingestion updates instead of
duplicating.

The fingerprint covers more than the body (Ch. 8 §8.8, Ch. 16 §16.6): a
document can be unchanged in wording and changed in meaning — an ACL flip
from public to staff, a new chunker, a new embedding space. All of those are
part of the fingerprint, so they all trigger a rebuild of that document.

Run the worker:            python -m src.rag.ingest
Enqueue a folder:          python -m src.rag.ingest enqueue ../data/documents
Versioned rebuild:         python -m src.rag.ingest rebuild ../data/documents
  (re-embeds every document in the CURRENT embedding space regardless of
   fingerprint, and marks documents missing from the folder as deleted)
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
CHUNKER_VERSION = "2"   # bump when chunking rules change: every doc rebuilds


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
        # A scanned PDF has no text layer at all; that needs OCR, separately.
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
    neighbors by ~12% of their SENTENCES so ideas straddling a boundary
    survive (Ch. 8 §8.3). The size target is an estimate (~4 chars/token),
    not an exact token count; a very long sentence can exceed it."""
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

    # Prepend a one-line situating note — a retrieval hypothesis worth
    # evaluating on your own corpus (Ch. 8 §8.3 "enrich").
    for c in chunks:
        c["text"] = f"From: {c['section_path']}\n{c['text']}"
    return chunks


# --------------------------------------------------------------------------
# Identity and fingerprints
# --------------------------------------------------------------------------
def source_identity(path: Path, root: Path | None) -> str:
    """A stable source identity: the path relative to the corpus root, so two
    files with the same name in different folders are different documents
    (Ch. 8 §8.8). Falls back to the bare filename when no root is known."""
    if root is not None:
        try:
            return path.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            pass
    return path.name


def document_fingerprint(body: str, acl: str, title: str) -> str:
    """Everything that changes the index entry, hashed together: body, trusted
    metadata (acl, title), chunker version, and the embedding space."""
    from .embed import embedding_space

    material = "\n".join([CHUNKER_VERSION, embedding_space(), acl, title, body])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# The worker
# --------------------------------------------------------------------------
def process_document(path: Path, session, redis_client=None, root: Path | None = None,
                     force: bool = False) -> int:
    from sqlalchemy import select

    from ..db.models import Chunk, Document
    from .embed import embed_text

    meta, body = parse_document(path)
    # The ACL comes from the frontmatter of a file YOU placed in the corpus —
    # a trusted ingestion policy. Never take an ACL from an uploaded file.
    acl = meta.get("acl", "public")
    title = meta.get("title", path.stem)
    source_uri = source_identity(path, root)
    fingerprint = document_fingerprint(body, acl, title)

    doc = session.execute(
        select(Document).where(Document.source_uri == source_uri)
    ).scalar_one_or_none()
    if (doc is not None and doc.sha256 == fingerprint and doc.status == "ingested"
            and not force):
        return 0  # unchanged in every way that matters — idempotent re-run
    if doc is None:
        doc = Document(source_uri=source_uri, sha256=fingerprint, acl=acl, status="pending")
        session.add(doc)
        session.flush()
    else:
        doc.sha256, doc.acl, doc.status = fingerprint, acl, "pending"
        session.query(Chunk).filter(Chunk.document_id == doc.id).delete()

    count = 0
    for chunk in chunk_markdown(body, title):
        vector = embed_text(chunk["text"], redis_client)
        session.add(Chunk(document_id=doc.id, section_path=chunk["section_path"],
                          text=chunk["text"], embedding=vector))
        count += 1
    doc.status = "ingested"
    return count


def corpus_paths(directory: str | Path) -> list[Path]:
    return sorted(p for p in Path(directory).rglob("*") if p.suffix.lower() in (".md", ".pdf"))


def enqueue_directory(redis_client, directory: str | Path, force: bool = False) -> int:
    root = Path(directory).resolve()
    paths = corpus_paths(root)
    for p in paths:
        redis_client.rpush(QUEUE_KEY, json.dumps({"path": str(p), "root": str(root), "force": force}))
    return len(paths)


def reconcile_deletions(session, directory: str | Path) -> int:
    """Mark documents that no longer exist in the folder as deleted and drop
    their chunks, so a removed policy cannot keep answering questions."""
    from sqlalchemy import select

    from ..db.models import Chunk, Document

    root = Path(directory).resolve()
    present = {source_identity(p, root) for p in corpus_paths(root)}
    removed = 0
    for doc in session.execute(select(Document)).scalars().all():
        if doc.status != "deleted" and doc.source_uri not in present:
            session.query(Chunk).filter(Chunk.document_id == doc.id).delete()
            doc.status = "deleted"
            removed += 1
    return removed


def run_worker() -> None:
    """Blocking queue consumer: jobs on, worker grinds — the request/worker
    split that keeps slow work off the user's request path (Ch. 11 §11.3).
    Teaching simplification: a destructive pop, so a crash mid-document loses
    that job; production queues acknowledge after the result is durable
    (Ch. 11 §11.7)."""
    import redis

    from ..config import settings
    from ..db.session import db_session
    from .embed import embedding_space

    r = redis.Redis.from_url(settings.redis_url)
    print(f"[ingest] worker listening on {QUEUE_KEY}; embedding space = {embedding_space()}",
          flush=True)
    while True:
        _, raw = r.blpop(QUEUE_KEY)
        job = json.loads(raw)
        path = Path(job["path"])
        root = Path(job["root"]) if job.get("root") else None
        try:
            with db_session() as s:
                n = process_document(path, s, r, root=root, force=bool(job.get("force")))
            print(f"[ingest] {path.name}: {n} chunks", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[ingest] FAILED {path.name}: {e}", flush=True)


def main(argv: list[str]) -> None:
    if len(argv) >= 2 and argv[1] in ("enqueue", "rebuild"):
        import redis

        from ..config import settings
        from .embed import embedding_space

        directory = argv[2] if len(argv) > 2 else "data/documents"
        r = redis.Redis.from_url(settings.redis_url)
        if argv[1] == "rebuild":
            from ..db.session import db_session

            with db_session() as s:
                removed = reconcile_deletions(s, directory)
            print(f"marked {removed} missing document(s) deleted")
        n = enqueue_directory(r, directory, force=(argv[1] == "rebuild"))
        print(f"enqueued {n} documents (force={argv[1] == 'rebuild'}) "
              f"for embedding space {embedding_space()}")
    else:
        run_worker()


if __name__ == "__main__":
    main(sys.argv)
