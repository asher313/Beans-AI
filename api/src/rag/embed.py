"""Embeddings for ingestion and retrieval.

If OPENAI_API_KEY is set, uses the OpenAI embeddings API over plain httpx
(1536-dim text-embedding-3-small — matching the chunks.embedding column).
Otherwise falls back to a deterministic local pseudo-embedding so the whole
pipeline runs offline in development. The fallback is NOT semantically
meaningful — it exists so the plumbing is testable without a key; real
retrieval quality requires a real embedding model (Ch. 8 §8.2). It is also
not a local inference model: choose the real route before the first
semantic ingestion (Ch. 16 §16.1).

Every vector belongs to an EMBEDDING SPACE — provider, model, dimensions —
and vectors from different spaces live on incompatible maps (Ch. 8 §8.8).
The space name is part of every cache key and of every document fingerprint
(see ingest.py), so switching from pseudo to real embeddings never reuses a
cached pseudo-vector and always triggers a rebuild (Ch. 11 §11.7).

Embeddings are cached in Redis by (space, text fingerprint) so repeat runs
inside one space are nearly free.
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
PSEUDO_MODEL = "pseudo-sha256-v1"   # the offline fallback's "model" name
CACHE_PREFIX = "beans:emb:"
CACHE_TTL_S = 60 * 60 * 24 * 30


def embedding_mode() -> str:
    """'openai' when a key is configured, else 'pseudo' (dev-only fallback)."""
    return "openai" if settings.openai_api_key else "pseudo"


def embedding_space() -> str:
    """The name of the vector space: mode:model:dimensions. Anything that
    changes this string changes the map, so it travels with every cache key
    and every ingested document (Ch. 8 §8.8)."""
    mode = embedding_mode()
    model = EMBEDDING_MODEL if mode == "openai" else PSEUDO_MODEL
    return f"{mode}:{model}:{EMBEDDING_DIM}"


def _fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cache_key(text: str) -> str:
    return f"{CACHE_PREFIX}{embedding_space()}:{_fingerprint(text)}"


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
    key = _cache_key(text)
    if redis_client is not None:
        cached = redis_client.get(key)
        if cached:
            return json.loads(cached)
    vector = _openai_embedding(text) if embedding_mode() == "openai" else _pseudo_embedding(text)
    if len(vector) != EMBEDDING_DIM:  # validate the dimension before it can reach the index
        raise ValueError(f"embedding has {len(vector)} dimensions; the index expects {EMBEDDING_DIM}")
    if redis_client is not None:
        redis_client.set(key, json.dumps(vector), ex=CACHE_TTL_S)
    return vector
