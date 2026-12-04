from datetime import datetime

from pydantic import AliasChoices, BaseModel, Field, PrivateAttr

from app.services.agents import discussion as chat
from app.services.game.schemas import AgentTurnResponse, TurnResponse

HUMAN_PLAYER_ID = "human"


class RoundState(BaseModel):
    id: str
    secret_word: str
    topic: str = Field(validation_alias=AliasChoices("topic", "imposter_hint"))
    imposter_player_id: str
    status: str
    playing_order: list[str]
    player_names_by_id: dict[str, str]
    prompt_technique: str
    current_player_index: int
    turns: list[TurnResponse]
    created_at: datetime
    include_human: bool = True
    discussion: chat.DiscussionState = Field(default_factory=chat.DiscussionState)
    discussion_duration_seconds: int = 120
    completed_clues: dict[str, AgentTurnResponse] = Field(default_factory=dict)
    _pending_clues: dict[str, AgentTurnResponse] = PrivateAttr(default_factory=dict)
    _skipped_clue_ids: set[str] = PrivateAttr(default_factory=set)


# Process-wide round state; not persisted.
ROUNDS: dict[str, RoundState] = {}
ACTIVE_GENERATION_ROUNDS: set[str] = set()
