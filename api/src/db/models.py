"""The system of record (Ch. 11, Ch. 15 §15.9).

Every table answers a chapter: tool_calls with tier and approved_by is the
audit trail; memories with source_msg and superseded_by implements the memory
rules; chunks carries the pgvector meaning index; documents.acl is the
permission tag the retriever filters on inside SQL; prompts holds the
versioned system prompts the context builder loads; sessions.cost_usd is the
running per-session cost total; approvals is the durable HITL queue (0002).
"""
from __future__ import annotations

import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON, CheckConstraint, DateTime, ForeignKey, Integer, Numeric, String, Text,
    UniqueConstraint, Uuid, func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# JSONB in production Postgres, generic JSON elsewhere (model-shaped payloads
# in JSON columns; anything filtered or joined on gets a real column — Ch. 11).
JsonCol = JSON().with_variant(JSONB(), "postgresql")

EMBEDDING_DIM = 1536


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(Text, unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Session(Base):
    __tablename__ = "sessions"
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"))
    # Running cost total per session (Ch. 11: cost accounting lives in the record).
    cost_usd: Mapped[float] = mapped_column(Numeric(10, 4), default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (CheckConstraint("role IN ('user','assistant','tool')", name="messages_role_check"),)
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("sessions.id"))
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[dict] = mapped_column(JsonCol)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ToolCall(Base):
    """The audit trail: every tool call, its tier, and — for gated actions —
    who approved it (Ch. 11: your compliance story and forensics kit)."""
    __tablename__ = "tool_calls"
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    tool: Mapped[str] = mapped_column(Text)
    args: Mapped[dict] = mapped_column(JsonCol)
    result: Mapped[dict] = mapped_column(JsonCol)
    tier: Mapped[str] = mapped_column(String(16))
    approved_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    latency_ms: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Memory(Base):
    """Long-term facts: source-linked and superseded, never contradicted (Ch. 8 §8.6)."""
    __tablename__ = "memories"
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"))
    fact: Mapped[str] = mapped_column(Text)
    source_msg: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    superseded_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Document(Base):
    __tablename__ = "documents"
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    source_uri: Mapped[str] = mapped_column(Text)
    sha256: Mapped[str] = mapped_column(String(64))
    # The permission tag the retriever filters on IN SQL (Ch. 8 §8.5, Ch. 14).
    acl: Mapped[str] = mapped_column(String(16), default="public")
    status: Mapped[str] = mapped_column(String(16), default="pending")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class Chunk(Base):
    __tablename__ = "chunks"
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("documents.id", ondelete="CASCADE"))
    section_path: Mapped[str] = mapped_column(Text, default="")
    text: Mapped[str] = mapped_column(Text)
    embedding = mapped_column(Vector(EMBEDDING_DIM), nullable=True)


class Prompt(Base):
    """Versioned system prompts, loaded by the context builder (Ch. 10, Ch. 16 §16.3).
    Prompts are configuration with behavior — versioned so rollback restores
    behavior, not just binaries (Ch. 13 §13.6)."""
    __tablename__ = "prompts"
    __table_args__ = (UniqueConstraint("name", "version", name="prompts_name_version_key"),)
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(Text)
    version: Mapped[int] = mapped_column(Integer, default=1)
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class Approval(Base):
    """A paused refund as a durable record (Ch. 16 §16.7): the queue survives
    restarts, and its status transition is atomic — pending -> approved or
    rejected exactly once."""
    __tablename__ = "approvals"
    __table_args__ = (CheckConstraint("status IN ('pending','approved','rejected')",
                                      name="approvals_status_check"),)
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    thread_id: Mapped[str] = mapped_column(Text, unique=True)
    user_id: Mapped[str] = mapped_column(Text)
    order_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    amount_usd: Mapped[float] = mapped_column(Numeric(10, 2))
    reason: Mapped[str] = mapped_column(Text, default="")
    review: Mapped[dict | None] = mapped_column(JsonCol, nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="pending")
    approved_by: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
