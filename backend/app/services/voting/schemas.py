from pydantic import BaseModel

class AgentVoteResponse(BaseModel):
    voter_agent_id: str
    voter_agent_name: str
    voted_for: str  # Stable participant ID.
    inference_mode: str


class VoteProgressResponse(BaseModel):
    voted_agent_id: str | None
    agent_votes: list[AgentVoteResponse]
    pending_agent_ids: list[str]


class VoteCountResponse(BaseModel):
    player_id: str
    player_name: str
    votes: int


class VoteResponse(BaseModel):
    voted_agent_id: str | None
    voted_agent_name: str | None
    secret_word: str
    imposter_was: str
    agent_votes: list[AgentVoteResponse]
    vote_counts: list[VoteCountResponse]
    group_voted_player_id: str | None
    group_voted_player_name: str | None
    imposter_won: bool
    round_winner: str
