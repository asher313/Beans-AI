"""Offline Recall@6 — retrieval's exam (Ch. 8 §8.7, Ch. 16 §16.2).

Recall@k is the fraction of labeled questions whose answer-bearing content
appears in the top k retrieved chunks. It is the system's ceiling: no prompt
wizardry can cite what retrieval didn't deliver. This runs offline against
your own labels — no model tokens, no risk — and is the highest-leverage
half-day in the whole build.

Requires the docker-compose stack (Postgres) and an ingested corpus:
    docker compose up -d && alembic upgrade head
    python -m src.rag.ingest enqueue data/documents   (with the worker running)
    python -m src.rag.recall_eval data/labeled_questions.json
"""
from __future__ import annotations

import json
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


def run(labels_path: str) -> float:
    from ..db.session import db_session
    from .embed import embed_text
    from .retrieve import retrieve

    questions = json.loads(Path(labels_path).read_text())
    hits = 0
    with db_session() as session:
        for q in questions:
            chunks = retrieve(
                q["question"], session=session, embed=embed_text,
                permitted_acl=tuple(q.get("acl", ["public"])), k=K,
                threshold=0.0,  # the exam measures raw recall; no gate
            )
            ok = question_hit(q, chunks)
            hits += ok
            marker = "PASS" if ok else "MISS"
            print(f"  [{marker}] {q['question'][:70]}  -> "
                  f"{[c.source for c in chunks][:3]}")
    recall = hits / len(questions) if questions else 0.0
    print(f"\nRecall@{K}: {recall:.2f}  ({hits}/{len(questions)})")
    if recall < 0.85:
        print("Below the 0.85 bar from Ch. 8 — tune chunking/hybrid weights before "
              "letting this retriever serve customers.")
    return recall


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/labeled_questions.json"
    run(path)
