"""Ingestion helper tests (Ch. 8 §8.3): frontmatter, structure-aware chunking,
sentence-safe splits, situating notes."""
from src.rag.ingest import chunk_markdown, parse_frontmatter


def test_frontmatter_parsed_and_stripped():
    meta, body = parse_frontmatter("---\nacl: staff\ntitle: Playbook\n---\n# Heading\nBody.")
    assert meta == {"acl": "staff", "title": "Playbook"}
    assert body.startswith("# Heading")


def test_no_frontmatter_defaults():
    meta, body = parse_frontmatter("# Just a doc\ntext")
    assert meta == {} and body.startswith("# Just a doc")


def test_chunks_carry_section_paths_and_situating_notes():
    body = "# Shipping\n\n## Delays\nDelays happen. We fix them.\n\n## Rates\nFlat $5.95."
    chunks = chunk_markdown(body, "Shipping Policy")
    paths = [c["section_path"] for c in chunks]
    assert any("Shipping > Delays" in p for p in paths)
    assert any("Shipping > Rates" in p for p in paths)
    # every chunk starts with the one-line situating note (Ch. 8 "enrich")
    assert all(c["text"].startswith("From: Shipping Policy > ") for c in chunks)


def test_fingerprint_changes_when_only_the_acl_or_embedding_space_changes(monkeypatch):
    """Ch. 8 §8.8 / Ch. 16 §16.6: unchanged wording, changed meaning. A
    public->staff flip and a switch of embedding space must both force a rebuild."""
    from src.config import settings
    from src.rag.ingest import document_fingerprint

    monkeypatch.setattr(settings, "openai_api_key", None)
    public = document_fingerprint("same body", "public", "Playbook")
    staff = document_fingerprint("same body", "staff", "Playbook")
    assert public != staff
    monkeypatch.setattr(settings, "openai_api_key", "sk-test")
    real_space = document_fingerprint("same body", "public", "Playbook")
    assert real_space != public


def test_embedding_cache_key_names_the_space(monkeypatch):
    from src.config import settings
    from src.rag.embed import _cache_key, embedding_space

    monkeypatch.setattr(settings, "openai_api_key", None)
    assert embedding_space().startswith("pseudo:")
    pseudo_key = _cache_key("hello")
    monkeypatch.setattr(settings, "openai_api_key", "sk-test")
    assert embedding_space().startswith("openai:text-embedding-3-small:1536")
    assert _cache_key("hello") != pseudo_key      # a real vector never reuses a pseudo one


def test_source_identity_is_relative_to_the_corpus_root(tmp_path):
    from src.rag.ingest import source_identity

    root = tmp_path / "docs"
    (root / "brewing").mkdir(parents=True)
    a = root / "guide.md"
    b = root / "brewing" / "guide.md"
    a.write_text("a"); b.write_text("b")
    assert source_identity(a, root) == "guide.md"
    assert source_identity(b, root) == "brewing/guide.md"   # same filename, different document


def test_long_sections_split_with_overlap_never_mid_sentence():
    sentence = "This sentence is exactly long enough to matter for chunk packing purposes. "
    body = "# Guide\n\n## Long\n" + sentence * 120
    chunks = chunk_markdown(body, "Guide")
    assert len(chunks) >= 2
    for c in chunks:
        assert c["text"].rstrip().endswith(".")  # sentence-safe boundaries
    # overlap: the second chunk repeats the tail of the first
    first_tail = chunks[0]["text"].split("From:")[-1].strip().split(". ")[-2]
    assert first_tail in chunks[1]["text"]
