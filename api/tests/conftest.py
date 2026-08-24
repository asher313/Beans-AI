"""Test setup. Unit tests require NO Docker, Postgres, Redis, network, or API
key — the graph runs against a fake LLM and an in-memory checkpointer, and the
registry records into a plain list (Ch. 6: nodes are plain functions, tested
token-free)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # .../api on sys.path
