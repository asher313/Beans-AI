"""Embeddings for ingestion and retrieval.

If OPENAI_API_KEY is set, uses the OpenAI embeddings API over plain httpx
(1536-dim text-embedding-3-small — matching the chunks.embedding column).
Otherwise falls back to a deterministic local pseudo-embedding so the whole
pipeline runs offline in development. The fallback is NOT semantically
meaningful — it exists so the plumbing is testable without a key; real
retrieval quality requires a real embedding model (Ch. 8 §8.2).

Whichever model builds an index must build all of it: vectors from different
embedding models live on incompatible maps (Ch. 8).

Embeddings are cached in Redis by text fingerprint so repeat ingestion runs
are nearly free (Ch. 11's embedding cache earning its keep).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct

import httpx

from ..config import settings

EMBEDDING_DIM = 1536
EMBEDDING_MODEL = "text-embedding-3-small"
CACHE_PREFIX = "beans:emb:"
CACHE_TTL_S = 60 * 60 * 24 * 30


def _fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _pseudo_embedding(text: str) -> list[float]:
    """Deterministic 1536-dim vector from repeated hashing. Dev-only fallback."""
    values: list[float] = []
    seed = text.encode("utf-8")
    counter = 0
    while len(values) < EMBEDDING_DIM:
        digest = hashlib.sha256(seed + struct.pack("<I", counter)).digest()
        values.extend(b / 255.0 - 0.5 for b in digest)
        counter += 1
    values = values[:EMBEDDING_DIM]
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


def _openai_embedding(text: str) -> list[float]:
    resp = httpx.post(
        "https://api.openai.com/v1/embeddings",
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json={"model": EMBEDDING_MODEL, "input": text[:8000]},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["data"][0]["embedding"]


def embed_text(text: str, redis_client=None) -> list[float]:
    key = CACHE_PREFIX + _fingerprint(text)
    if redis_client is not None:
        cached = redis_client.get(key)
        if cached:
            return json.loads(cached)
    vector = _openai_embedding(text) if settings.openai_api_key else _pseudo_embedding(text)
    if redis_client is not None:
        redis_client.set(key, json.dumps(vector), ex=CACHE_TTL_S)
    return vector
