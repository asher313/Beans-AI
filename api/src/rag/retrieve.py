"""The retrieval ladder as one function (Ch. 8 §8.5, Ch. 16 §16.2).

rewrite the query standalone (small model) -> vector search AND lexical
search, BOTH permission-filtered in the SQL WHERE clause -> reciprocal-rank
fusion -> optional rerank hook -> keep top 6 -> answerability gate (return
empty below the evidence thresholds, so callers say "I don't have that"
instead of improvising — and the product node's CODE, not its prompt,
turns an empty result into an abstention; Ch. 16 §16.6).

The ACL filter lives in SQL, where no model can talk its way past it —
Ch. 14 Principle One in the flesh: the retriever is a security boundary.

The lexical half is PostgreSQL full-text search (ts_rank), not BM25: related
purpose, different scoring. Identifiers such as order numbers belong to
authorized structured tool queries, not to document search.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from pydantic import BaseModel
from sqlalchemy import text as sql

K_FINAL = 6
FETCH_K = 30
RRF_K = 60                    # standard reciprocal-rank-fusion constant
# The two evidence scores are NOT on one calibrated scale (cosine similarity
# in 0..1 versus ts_rank), so each side has its own threshold (Ch. 16 §16.6).
# Tune both against labeled answerable AND unanswerable questions.
SIMILARITY_THRESHOLD = 0.35   # vector side: cosine similarity
KEYWORD_THRESHOLD = 0.05      # lexical side: ts_rank


@dataclass
class Candidate:
    id: str
    source: str
    section: str
    text: str
    vector_score: float = 0.0   # cosine similarity, 0..1
    keyword_score: float = 0.0  # ts_rank
    fused_score: float = 0.0


class RewrittenQuery(BaseModel):
    standalone_query: str


# --------------------------------------------------------------------------
# Pure helpers (unit-tested without a database)
# --------------------------------------------------------------------------
def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score(id) = sum over lists of 1/(k + rank).
    Merges RANKS, not raw scores — simple, effective, and tolerant of
    incomparable underlying scores (Ch. 8)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def apply_answerability_gate(
    candidates: list[Candidate],
    threshold: float = SIMILARITY_THRESHOLD,
    keyword_threshold: float = KEYWORD_THRESHOLD,
) -> list[Candidate]:
    """If even the best evidence is weak, return NOTHING: 'I don't have that
    information' beats an improvisation (Ch. 8 §8.5). Each evidence type is
    judged against its own bar: vector similarity against `threshold`,
    lexical rank against `keyword_threshold`. A score is not a probability
    of correctness — measure false acceptance and false rejection on labeled
    questions before trusting either number (Ch. 8 §8.8)."""
    if not candidates:
        return []
    best_vector = max(c.vector_score for c in candidates)
    best_keyword = max(c.keyword_score for c in candidates)
    return candidates if (best_vector >= threshold or best_keyword >= keyword_threshold) else []


def rewrite_query(llm, query: str, history: list[dict] | None) -> str:
    """Turn conversational fragments ('what about decaf?') into a standalone
    search phrase using history — a classify-route call, the small model
    earning its keep again (Ch. 8 §8.5). Falls back to the raw query."""
    if llm is None or not history:
        return query
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    try:
        result = llm.complete(
            "classify",
            [
                {"role": "system", "content": (
                    "Rewrite the customer's latest message as ONE standalone search query "
                    "for Sunrise Coffee's help docs. Reply as JSON: "
                    '{"standalone_query": "..."}'
                )},
                {"role": "user", "content": f"<history>\n{transcript}\n</history>\n\nLatest: {query}"},
            ],
            schema=RewrittenQuery,
        )
        return result.standalone_query or query
    except Exception:
        return query  # retrieval degrades gracefully; it never crashes the turn


# --------------------------------------------------------------------------
# The ladder
# --------------------------------------------------------------------------
def retrieve(
    query: str,
    *,
    session,                      # SQLAlchemy session
    embed: Callable[[str], list[float]],
    permitted_acl: Sequence[str] = ("public",),
    llm=None,
    history: list[dict] | None = None,
    k: int = K_FINAL,
    fetch_k: int = FETCH_K,
    threshold: float = SIMILARITY_THRESHOLD,
    keyword_threshold: float = KEYWORD_THRESHOLD,
    rerank: Callable[[str, list[Candidate]], list[Candidate]] | None = None,
    tracer=None,
) -> list[Candidate]:
    standalone = rewrite_query(llm, query, history)
    qvec = embed(standalone)
    acl = list(permitted_acl)

    # Vector search — ACL filtered IN the WHERE clause (the security boundary).
    # Deleted documents never answer: status is filtered too (Ch. 8 §8.8).
    vector_rows = session.execute(sql(
        """
        SELECT c.id::text AS id, d.source_uri AS source, c.section_path AS section,
               c.text AS text, 1 - (c.embedding <=> CAST(:qvec AS vector)) AS score
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE d.acl = ANY(:acl) AND d.status = 'ingested' AND c.embedding IS NOT NULL
        ORDER BY c.embedding <=> CAST(:qvec AS vector)
        LIMIT :fetch_k
        """
    ), {"qvec": str(qvec), "acl": acl, "fetch_k": fetch_k}).mappings().all()

    # Lexical search (Postgres full-text; the second half of hybrid search).
    keyword_rows = session.execute(sql(
        """
        SELECT c.id::text AS id, d.source_uri AS source, c.section_path AS section,
               c.text AS text,
               ts_rank(to_tsvector('english', c.text), plainto_tsquery('english', :q)) AS score
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE d.acl = ANY(:acl) AND d.status = 'ingested'
          AND to_tsvector('english', c.text) @@ plainto_tsquery('english', :q)
        ORDER BY score DESC
        LIMIT :fetch_k
        """
    ), {"q": standalone, "acl": acl, "fetch_k": fetch_k}).mappings().all()

    by_id: dict[str, Candidate] = {}
    for row in vector_rows:
        by_id[row["id"]] = Candidate(id=row["id"], source=row["source"], section=row["section"] or "",
                                     text=row["text"], vector_score=float(row["score"]))
    for row in keyword_rows:
        cand = by_id.setdefault(row["id"], Candidate(id=row["id"], source=row["source"],
                                                     section=row["section"] or "", text=row["text"]))
        cand.keyword_score = float(row["score"])

    # Reciprocal-rank fusion of the two rankings.
    fused = rrf_fuse([[r["id"] for r in vector_rows], [r["id"] for r in keyword_rows]])
    candidates = []
    for cid, score in fused:
        cand = by_id[cid]
        cand.fused_score = score
        candidates.append(cand)

    # Optional rerank hook: a careful second look over a generous first pass.
    # None is wired by default; a cross-encoder or hosted reranker drops in here.
    if rerank is not None:
        candidates = rerank(standalone, candidates)

    top = apply_answerability_gate(candidates[:k], threshold, keyword_threshold)
    if tracer is not None:
        tracer.log_retrieval(query=standalone, permitted_acl=acl,
                             chunk_ids=[c.id for c in top],
                             scores=[round(c.fused_score, 5) for c in top],
                             gated_empty=not top)
    return top
