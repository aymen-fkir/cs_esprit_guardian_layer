"""drop raw_readings and index processed_readings by reading_id

Revision ID: d8e9f0a1b2c3
Revises: c7d8e9f0a1b2
Create Date: 2026-12-10 20:30:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "d8e9f0a1b2c3"
down_revision: str | Sequence[str] | None = "c7d8e9f0a1b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Drop raw_reading_id FK/column, add unique reading_id, and drop raw_readings."""
    with op.batch_alter_table("processed_readings") as batch_op:
        batch_op.drop_index("ix_processed_readings_raw_reading_id")
        batch_op.drop_constraint(
            "processed_readings_raw_reading_id_fkey", type_="foreignkey"
        )
        batch_op.drop_constraint(
            "processed_readings_raw_reading_id_key", type_="unique"
        )
        batch_op.drop_column("raw_reading_id")
        batch_op.add_column(
            sa.Column("reading_id", sa.String(length=255), nullable=True)
        )
        batch_op.create_unique_constraint(
            "uq_processed_readings_reading_id", ["reading_id"]
        )
        batch_op.create_index("ix_processed_readings_reading_id", ["reading_id"])

    op.drop_table("raw_readings")


def downgrade() -> None:
    """Recreate raw_readings and restore raw_reading_id FK/column."""
    op.create_table(
        "raw_readings",
        sa.Column(
            "id", sa.BigInteger().with_variant(sa.Integer(), "sqlite"), nullable=False
        ),
        sa.Column(
            "data",
            sa.JSON().with_variant(
                postgresql.JSONB(astext_type=sa.Text()), "postgresql"
            ),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )

    with op.batch_alter_table("processed_readings") as batch_op:
        batch_op.drop_index("ix_processed_readings_reading_id")
        batch_op.drop_constraint("uq_processed_readings_reading_id", type_="unique")
        batch_op.drop_column("reading_id")
        batch_op.add_column(
            sa.Column(
                "raw_reading_id",
                sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
                nullable=False,
            )
        )
        batch_op.create_unique_constraint(
            "processed_readings_raw_reading_id_key", ["raw_reading_id"]
        )
        batch_op.create_foreign_key(
            "processed_readings_raw_reading_id_fkey",
            "raw_readings",
            ["raw_reading_id"],
            ["id"],
        )
        batch_op.create_index(
            "ix_processed_readings_raw_reading_id", ["raw_reading_id"]
        )
