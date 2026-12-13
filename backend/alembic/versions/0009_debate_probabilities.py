"""Store the probability distribution for each replay snapshot."""

import sqlalchemy as sa
from alembic import op


revision = "0009_debate_probabilities"
down_revision = "0008_debate_thoughts"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("debate_thoughts", sa.Column("probabilities", sa.JSON(), nullable=True))


def downgrade():
    raise RuntimeError("Automatic downgrade is disabled to preserve debate replay history.")
