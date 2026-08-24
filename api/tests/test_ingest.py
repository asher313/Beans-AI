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
