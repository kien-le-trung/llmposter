"""Store optional recipient and source references for discussion replies."""

import sqlalchemy as sa
from alembic import op

revision = "0006_discussion_replies"
down_revision = "0005_non_imposter_clue_examples"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("discussion_messages", sa.Column("recipient_player_id", sa.String(64), nullable=True))
    op.add_column("discussion_messages", sa.Column("reply_to", sa.String(96), nullable=True))


def downgrade():
    raise RuntimeError("Automatic downgrade is disabled to preserve discussion replies.")
