"""Retrieval helper tests (Ch. 8 §8.5): reciprocal-rank fusion, the
answerability gate, and query-rewrite fallback — pure logic, no database."""
from fakes import FakeLLM
from src.rag.retrieve import (
    Candidate, RewrittenQuery, apply_answerability_gate, rewrite_query, rrf_fuse,
)


def test_rrf_fusion_prefers_ids_ranked_well_in_both_lists():
    vector_ranking = ["a", "b", "c"]
    keyword_ranking = ["b", "c", "d"]
    fused = rrf_fuse([vector_ranking, keyword_ranking])
    ids = [cid for cid, _ in fused]
    assert ids[0] == "b"                    # top-2 in both lists wins
    assert set(ids) == {"a", "b", "c", "d"}  # union of both lists
    scores = dict(fused)
    assert scores["b"] > scores["a"] > scores["d"]


def test_rrf_scores_are_rank_based():
    fused = dict(rrf_fuse([["x"], ["x"]], k=60))
    assert abs(fused["x"] - 2 / 61) < 1e-9


def test_answerability_gate_returns_empty_below_threshold():
    weak = [Candidate(id="c1", source="s", section="", text="t", vector_score=0.10),
            Candidate(id="c2", source="s", section="", text="t", vector_score=0.20)]
    assert apply_answerability_gate(weak, threshold=0.35) == []


def test_answerability_gate_passes_on_strong_evidence_from_either_side():
    strong_vector = [Candidate(id="c1", source="s", section="", text="t", vector_score=0.80)]
    assert apply_answerability_gate(strong_vector, threshold=0.35) == strong_vector
    # exact-string questions may score weakly on vectors but strongly on keywords
    strong_keyword = [Candidate(id="c2", source="s", section="", text="ORD-10021",
                                vector_score=0.05, keyword_score=0.90)]
    assert apply_answerability_gate(strong_keyword, threshold=0.35) == strong_keyword


def test_gate_on_empty_input():
    assert apply_answerability_gate([], threshold=0.35) == []


def test_gate_judges_each_evidence_type_against_its_own_bar():
    # cosine similarity and ts_rank are not on one scale (Ch. 16 §16.6):
    # a lexical hit below the KEYWORD bar does not pass just because it is
    # above the (unrelated) vector threshold number.
    weak_lexical = [Candidate(id="c", source="s", section="", text="t",
                              vector_score=0.0, keyword_score=0.02)]
    assert apply_answerability_gate(weak_lexical, threshold=0.35, keyword_threshold=0.05) == []
    assert apply_answerability_gate(weak_lexical, threshold=0.35, keyword_threshold=0.01) == weak_lexical


def test_rewrite_query_uses_small_model_with_history():
    llm = FakeLLM()
    llm.script("classify", RewrittenQuery(standalone_query="caffeine content of Sunrise decaf"))
    history = [{"role": "user", "content": "Tell me about your decaf"},
               {"role": "assistant", "content": "Swiss Water Process..."}]
    assert rewrite_query(llm, "what about caffeine?", history) == "caffeine content of Sunrise decaf"
    assert llm.calls[0]["route"] == "classify"  # the small tier earns its keep


def test_rewrite_query_falls_back_gracefully():
    assert rewrite_query(None, "plain question", None) == "plain question"
    failing = FakeLLM()  # unscripted -> raises inside -> fallback to raw query
    assert rewrite_query(failing, "q", [{"role": "user", "content": "hi"}]) == "q"
