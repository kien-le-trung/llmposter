"""Store worked examples for non-imposter clue retrieval."""

import sqlalchemy as sa
from alembic import op

revision = "0005_non_imposter_clue_examples"
down_revision = "0004_imposter_clue_examples"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "non_imposter_clue_examples",
        sa.Column("round_id", sa.String(36), primary_key=True),
        sa.Column("player_id", sa.String(64), primary_key=True),
        sa.Column("secret_word", sa.Text(), nullable=False),
        sa.Column("clue", sa.Text(), nullable=False),
        sa.Column("embedding", sa.JSON(), nullable=True),
        sa.Column("embedding_model", sa.String(120), nullable=True),
    )


def downgrade():
    raise RuntimeError("Automatic downgrade is disabled to preserve collected clue examples.")
