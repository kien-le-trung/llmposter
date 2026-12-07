"""Store private episodic annotations for discussion messages."""

import sqlalchemy as sa
from alembic import op

revision = "0007_discussion_episodes"
down_revision = "0006_discussion_replies"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("discussion_messages", sa.Column("episode", sa.JSON(none_as_null=True), nullable=True))


def downgrade():
    raise RuntimeError("Automatic downgrade is disabled to preserve discussion episodes.")
