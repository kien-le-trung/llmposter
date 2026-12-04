"""Store worked examples for imposter clue retrieval."""

import sqlalchemy as sa
from alembic import op

revision = "0004_imposter_clue_examples"
down_revision = "0003_word_feedback"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "imposter_clue_examples",
        sa.Column("round_id", sa.String(36), primary_key=True),
        sa.Column("hint", sa.Text(), nullable=False),
        sa.Column("previous_clues", sa.JSON(), nullable=False),
        sa.Column("clue", sa.Text(), nullable=False),
        sa.Column("is_opening", sa.Boolean(), nullable=False),
        sa.Column("embedding", sa.JSON(), nullable=True),
        sa.Column("embedding_model", sa.String(120), nullable=True),
    )


def downgrade():
    raise RuntimeError("Automatic downgrade is disabled to preserve collected clue examples.")
