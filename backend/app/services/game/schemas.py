from datetime import datetime
from typing import Literal

from pydantic import AliasChoices, BaseModel, Field, field_validator

from app.services.agents import discussion as chat
from app.services.agents.debate_agent import ReplyReference
from app.services.word_bank import normalize_topic


class AgentTurnResponse(BaseModel):
    agent_id: str
    agent_name: str
    agent_response: str
    inference_mode: str


class TurnResponse(BaseModel):
    id: str
    sequence: int
    user_prompt: str
    responses: list[AgentTurnResponse]
    created_at: datetime


class PlayerResponse(BaseModel):
    id: str
    name: str
    kind: str


class RoundResponse(BaseModel):
    id: str
    visible_word: str | None
    topic: str
    imposter_hint: str | None
    user_role: str
    prompt_technique: str
    status: str
    discussion: chat.DiscussionState
    playing_order: list[PlayerResponse]
    current_player_id: str | None
    current_player_name: str | None
    turns: list[TurnResponse]
    created_at: datetime


class ReplaySuspectedPlayer(BaseModel):
    player_id: str
    player_name: str
    text: str
    evidence: list[int]


class ReplayAgent(BaseModel):
    player_id: str
    player_name: str
    role: Literal["regular", "imposter"]


class ReplayThought(BaseModel):
    agent_id: str
    agent_name: str
    role: Literal["regular", "imposter"]
    memory_version: int
    processed_through: int
    created_at: datetime
    suspicions: list[ReplaySuspectedPlayer]
    probabilities: dict[str, float] | None = None


class RoundReplayResponse(BaseModel):
    round_id: str
    agents: list[ReplayAgent]
    messages: list[chat.DiscussionMessage]
    thoughts: list[ReplayThought]


class CreateRoundRequest(BaseModel):
    human_name: str | None = Field(default=None, min_length=1, max_length=40)
    secret_word: str | None = Field(default=None, min_length=1, max_length=80)
    topic: str | None = Field(
        default=None, min_length=1, max_length=160,
        validation_alias=AliasChoices("topic", "imposter_hint"),
    )
    prompt_technique: str | None = Field(default=None, min_length=1, max_length=80)
    include_human: bool = True

    @field_validator("human_name", mode="before")
    @classmethod
    def trim_human_name(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator("topic", mode="before")
    @classmethod
    def clean_topic(cls, value):
        return normalize_topic(value) if isinstance(value, str) else value


class VoteRequest(BaseModel):
    agent_id: str | None = None


class SubmitClueRequest(BaseModel):
    clue: str = Field(min_length=1, max_length=200)


class SubmitDiscussionComment(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    reply_to: ReplyReference | None = None


class SubmitWordFeedback(BaseModel):
    answer: Literal["yes", "no"]


class WordFeedbackResponse(BaseModel):
    round_id: str
    answer: Literal["yes", "no"]
