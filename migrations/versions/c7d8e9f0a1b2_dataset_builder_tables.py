"""dataset_builder_tables

Revision ID: c7d8e9f0a1b2
Revises: 6f5b9f5ad44c
Create Date: 2026-11-27 18:10:00.000000

"""

from collections.abc import Sequence
from pathlib import Path

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "c7d8e9f0a1b2"
down_revision: str | Sequence[str] | None = "6f5b9f5ad44c"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SQL_DIR = Path(__file__).resolve().parent.parent / "sql" / revision


def _read_sql(filename: str) -> str:
    return (SQL_DIR / filename).read_text(encoding="utf-8")


def upgrade() -> None:
    json_type = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
    op.create_table(
        "dataset_build_checkpoints",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("horizon", sa.String(length=32), nullable=False),
        sa.Column("last_window_end", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_id", sa.BigInteger(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("horizon", name="uq_dataset_build_checkpoints_horizon"),
    )
    op.create_table(
        "dataset_build_artifacts",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("uri", sa.String(length=1024), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("horizon", sa.String(length=32), nullable=False),
        sa.Column("feature_schema", json_type, nullable=False),
        sa.Column("label_model", sa.String(length=255), nullable=False),
        sa.Column("label_model_version", sa.String(length=64), nullable=False),
        sa.Column("row_counts_split", json_type, nullable=False),
        sa.Column("row_counts_class", json_type, nullable=False),
        sa.Column("time_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("time_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.execute(_read_sql("grant_access.sql"))
    op.execute(_read_sql("rls_policies.sql"))


def downgrade() -> None:
    op.execute(_read_sql("rls_policies_down.sql"))
    op.execute(_read_sql("grant_access_down.sql"))
    op.drop_table("dataset_build_artifacts")
    op.drop_table("dataset_build_checkpoints")
