"""Persist private debate suspicion snapshots for post-game replay."""

import sqlalchemy as sa
from alembic import op


revision = "0008_debate_thoughts"
down_revision = "0007_discussion_episodes"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "debate_thoughts",
        sa.Column("round_id", sa.String(length=36), primary_key=True),
        sa.Column("agent_id", sa.String(length=64), primary_key=True),
        sa.Column("memory_version", sa.Integer(), primary_key=True),
        sa.Column("agent_name", sa.String(length=120), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("processed_through", sa.Integer(), nullable=False),
        sa.Column("suspicions", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )


def downgrade():
    raise RuntimeError("Automatic downgrade is disabled to preserve debate replay history.")
