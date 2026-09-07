"""Retrieval's exam, offline (Ch. 8 §8.7–8.8, Ch. 16 §16.2).

Two numbers, honestly named:

  Hit Rate@k  — for each labeled ANSWERABLE question, did at least one of the
                top-k chunks come from the labeled document (and contain the
                labeled phrase)? Each question has one labeled source, so
                this coincides with relevant-item Recall@k; it is reported as
                a hit rate because that is what the label design measures.
  Abstention  — for each labeled UNANSWERABLE question ("doc": null), did the
                gate return NOTHING? The false-acceptance rate is the share of
                unanswerable questions that still produced evidence.

Answerable questions are scored with the gate OFF (raw retrieval quality);
unanswerable questions are scored with the production gate ON. Hosted query
embeddings cost money even though nothing is generated. Record hits, question
count, embedding space, code revision, and corpus version with every run,
and keep a held-out set separate from the one you tune on.

Requires the docker-compose stack (Postgres) and an ingested corpus:
    docker compose up -d db redis && alembic upgrade head
    python -m src.rag.ingest enqueue ../data/documents   (with the worker running)
    python -m src.rag.recall_eval ../data/labeled_questions.json
    python -m src.rag.recall_eval ../data/labeled_questions_heldout.json
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

K = 6


def question_hit(question: dict, chunks) -> bool:
    """A question is a hit if any top-k chunk comes from the labeled document
    and (when given) contains the labeled phrase. Whitespace is normalized on
    both sides so a phrase wrapped across a line break in the source document
    still counts — the exam grades meaning, not line layout."""
    doc = question["doc"]
    phrase = " ".join(question.get("must_contain", "").lower().split())
    for chunk in chunks:
        if not chunk.source.endswith(doc):
            continue
        text = " ".join(chunk.text.lower().split())
        if not phrase or phrase in text:
            return True
    return False


def _revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def run(labels_path: str) -> dict:
    from ..db.session import db_session
    from .embed import embed_text, embedding_space
    from .retrieve import retrieve

    questions = json.loads(Path(labels_path).read_text())
    answerable = [q for q in questions if q.get("doc")]
    unanswerable = [q for q in questions if not q.get("doc")]
    hits = 0
    false_accepts = 0
    with db_session() as session:
        for q in answerable:
            chunks = retrieve(
                q["question"], session=session, embed=embed_text,
                permitted_acl=tuple(q.get("acl", ["public"])), k=K,
                threshold=0.0, keyword_threshold=0.0,  # raw retrieval; no gate
            )
            ok = question_hit(q, chunks)
            hits += ok
            print(f"  [{'PASS' if ok else 'MISS'}] {q['question'][:70]}  -> "
                  f"{[c.source for c in chunks][:3]}")
        for q in unanswerable:
            chunks = retrieve(  # production gate ON: the right answer is nothing
                q["question"], session=session, embed=embed_text,
                permitted_acl=tuple(q.get("acl", ["public"])), k=K,
            )
            accepted = bool(chunks)
            false_accepts += accepted
            print(f"  [{'LEAK' if accepted else 'ABSTAIN'}] (unanswerable) {q['question'][:60]}")

    hit_rate = hits / len(answerable) if answerable else 0.0
    fa_rate = false_accepts / len(unanswerable) if unanswerable else 0.0
    print(f"\nHit Rate@{K} (document/phrase): {hit_rate:.2f}  ({hits}/{len(answerable)})")
    if unanswerable:
        print(f"Gate false-acceptance rate: {fa_rate:.2f}  "
              f"({false_accepts}/{len(unanswerable)} unanswerable questions leaked)")
    print(f"embedding space = {embedding_space()} · code revision = {_revision()} · "
          f"labels = {Path(labels_path).name}")
    if hit_rate < 0.85:
        print("Below the 0.85 illustrative target from Ch. 8 — investigate the misses "
              "before letting this retriever serve customers.")
    return {"hit_rate": hit_rate, "hits": hits, "answerable": len(answerable),
            "false_acceptance_rate": fa_rate, "unanswerable": len(unanswerable)}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/labeled_questions.json"
    run(path)
