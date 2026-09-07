"""Durable approvals — the pending-refund queue as a record, not a dictionary
(Ch. 16 §16.7, Ch. 17 §17.5 Gate Four).

One row per paused refund: who asked, for what, the review verdict, and an
atomic status transition (pending -> approved | rejected) so two clicks can
never consume one approval twice and a restart never loses the queue.

Revision ID: 0002
Revises: 0001
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "approvals",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("thread_id", sa.Text, nullable=False, unique=True),   # the paused graph run
        sa.Column("user_id", sa.Text, nullable=False),                  # the customer (demo id)
        sa.Column("order_id", sa.Text),
        sa.Column("amount_usd", sa.Numeric(10, 2), nullable=False),
        sa.Column("reason", sa.Text, server_default=""),
        sa.Column("review", JSONB),                                     # the review node's verdict
        sa.Column("status", sa.String(16), nullable=False, server_default="pending"),
        sa.Column("approved_by", sa.Text),                              # verified staff name
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column("decided_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("status IN ('pending','approved','rejected')", name="approvals_status_check"),
    )
    op.create_index("idx_approvals_status", "approvals", ["status"])


def downgrade() -> None:
    op.drop_table("approvals")
