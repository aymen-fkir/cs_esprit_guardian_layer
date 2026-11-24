"""guardian_layer_grants_and_rls

Revision ID: 6f5b9f5ad44c
Revises: 66aff83d5f38
Create Date: 2026-11-24 17:55:09.243197

"""

from collections.abc import Sequence
from pathlib import Path

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "6f5b9f5ad44c"
down_revision: str | Sequence[str] | None = "66aff83d5f38"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# SQL is snapshotted per revision (migrations/sql/<revision>/) so later edits
# to "current" SQL can never rewrite the history of this migration.
SQL_DIR = Path(__file__).resolve().parent.parent / "sql" / revision


def _read_sql(filename: str) -> str:
    return (SQL_DIR / filename).read_text(encoding="utf-8")


def upgrade() -> None:
    op.execute(_read_sql("grant_access.sql"))
    op.execute(_read_sql("rls_policies.sql"))


def downgrade() -> None:
    op.execute(_read_sql("rls_policies_down.sql"))
    op.execute(_read_sql("grant_access_down.sql"))
