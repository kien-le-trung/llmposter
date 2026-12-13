from datetime import datetime

from sqlalchemy import JSON, Boolean, CheckConstraint, DateTime, Float, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base


class AgentConfigModel(Base):
    __tablename__ = "agent_configs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    role: Mapped[str] = mapped_column(String(64), nullable=False, default="candidate")
    system_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    temperature: Mapped[float] = mapped_column(Float, nullable=False, default=0.7)
    top_p: Mapped[float] = mapped_column(Float, nullable=False, default=0.9)
    max_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=24)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class ClueModel(Base):
    __tablename__ = "clues"
    __table_args__ = (UniqueConstraint("round_id", "player_id", "sequence"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    round_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    player_id: Mapped[str] = mapped_column(String(64), nullable=False)
    player_name: Mapped[str] = mapped_column(String(120), nullable=False)
    clue: Mapped[str] = mapped_column(Text, nullable=False)
    inference_mode: Mapped[str | None] = mapped_column(String(64))
    sequence: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class ImposterClueExampleModel(Base):
    __tablename__ = "imposter_clue_examples"

    round_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    hint: Mapped[str] = mapped_column(Text, nullable=False)
    previous_clues: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    clue: Mapped[str] = mapped_column(Text, nullable=False)
    is_opening: Mapped[bool] = mapped_column(Boolean, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(JSON(none_as_null=True))
    embedding_model: Mapped[str | None] = mapped_column(String(120))


class NonImposterClueExampleModel(Base):
    __tablename__ = "non_imposter_clue_examples"

    round_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    player_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    secret_word: Mapped[str] = mapped_column(Text, nullable=False)
    clue: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(JSON(none_as_null=True))
    embedding_model: Mapped[str | None] = mapped_column(String(120))


class VoteModel(Base):
    __tablename__ = "votes"
    __table_args__ = (UniqueConstraint("round_id", "voter_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    round_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    voter_id: Mapped[str] = mapped_column(String(64), nullable=False)
    voter_name: Mapped[str] = mapped_column(String(120), nullable=False)
    voted_for_id: Mapped[str | None] = mapped_column(String(64))
    voted_for_name: Mapped[str | None] = mapped_column(String(120))
    raw_vote: Mapped[str | None] = mapped_column(Text)
    inference_mode: Mapped[str | None] = mapped_column(String(64))
    imposter_won: Mapped[bool | None] = mapped_column(Boolean)
    round_winner: Mapped[str | None] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class DiscussionMessageModel(Base):
    __tablename__ = "discussion_messages"
    __table_args__ = (UniqueConstraint("round_id", "sequence"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    round_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    player_id: Mapped[str] = mapped_column(String(64), nullable=False)
    player_name: Mapped[str] = mapped_column(String(120), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    inference_mode: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    recipient_player_id: Mapped[str | None] = mapped_column(String(64))
    reply_to: Mapped[str | None] = mapped_column(String(96))
    episode: Mapped[dict | None] = mapped_column(JSON(none_as_null=True), nullable=True)


class DebateThoughtModel(Base):
    __tablename__ = "debate_thoughts"

    round_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    agent_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    memory_version: Mapped[int] = mapped_column(Integer, primary_key=True)
    agent_name: Mapped[str] = mapped_column(String(120), nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    processed_through: Mapped[int] = mapped_column(Integer, nullable=False)
    suspicions: Mapped[list[dict]] = mapped_column(JSON, nullable=False)
    probabilities: Mapped[dict[str, float] | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(),
    )


class WordFeedbackModel(Base):
    __tablename__ = "word_feedback"
    __table_args__ = (CheckConstraint("answer IN ('yes', 'no')", name="ck_word_feedback_answer"),)

    round_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    secret_word: Mapped[str] = mapped_column(String(80), nullable=False)
    given_word: Mapped[str] = mapped_column(String(160), nullable=False)
    user_role: Mapped[str] = mapped_column(String(16), nullable=False)
    answer: Mapped[str] = mapped_column(String(3), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now(),
    )
