from datetime import UTC, datetime

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import DebateThoughtModel, DiscussionMessageModel
from app.db.session import Base, get_db
from app.main import create_app
from app.services.agents.discussion import DiscussionMessage, DiscussionState
from app.services.game.state import HUMAN_PLAYER_ID, ROUNDS, RoundState
from app.services.agents.runtime_agents import list_static_agent_configs


def make_state(status="complete"):
    agents = list_static_agent_configs()
    roster = [HUMAN_PLAYER_ID, *[agent.id for agent in agents]]
    names = {HUMAN_PLAYER_ID: "You", **{agent.id: agent.name for agent in agents}}
    imposter = agents[0].id
    state = RoundState(
        id="replay-test", secret_word="satellite", topic="orbit", imposter_player_id=imposter,
        status=status, playing_order=roster, player_names_by_id=names,
        prompt_technique="few_shot", current_player_index=len(roster), turns=[],
        created_at=datetime.now(UTC), discussion=DiscussionState(messages=[
            DiscussionMessage(id="comment-1", player_id="human", player_name="You",
                              text="That argument changed my mind.", sequence=1, inference_mode="human",
                              created_at=datetime.now(UTC)),
        ]),
    )
    return state


def test_completed_round_replay_returns_thoughts_and_evidence(monkeypatch):
    state = make_state()
    ROUNDS.clear()
    ROUNDS[state.id] = state
    database = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(database, tables=[DiscussionMessageModel.__table__, DebateThoughtModel.__table__])
    scores = {player: float(player == "human")
              for player in state.playing_order if player != state.imposter_player_id}
    with Session(database) as db:
        db.add(DiscussionMessageModel(
            id="comment-1", round_id=state.id, player_id="human", player_name="You",
            text="That argument changed my mind.", sequence=1, inference_mode="human",
            created_at=datetime.now(UTC),
        ))
        db.add(DebateThoughtModel(
            round_id=state.id, agent_id=state.imposter_player_id, agent_name=state.player_names_by_id[state.imposter_player_id],
            role="imposter", memory_version=1, processed_through=1,
            suspicions=[{"player_id": "human", "text": "Their argument was too polished", "evidence": [1]}],
            probabilities=scores,
        ))
        db.commit()

    app = create_app(Settings(_env_file=None, inference_mode="fake"))

    def get_test_db():
        with Session(database) as db:
            yield db

    app.dependency_overrides[get_db] = get_test_db
    with TestClient(app) as client:
        response = client.get(f"/rounds/{state.id}/replay")
    assert response.status_code == 200
    replay = response.json()
    assert replay["agents"][0]["role"] == "imposter"
    assert replay["messages"][0]["sequence"] == 1
    assert replay["thoughts"][0]["processed_through"] == 1
    assert replay["thoughts"][0]["probabilities"] == scores
    assert replay["thoughts"][0]["suspicions"][0] == {
        "player_id": "human", "player_name": "You",
        "text": "Their argument was too polished", "evidence": [1],
    }
    database.dispose()


def test_replay_is_unavailable_until_round_is_complete():
    state = make_state("discussion")
    ROUNDS.clear()
    ROUNDS[state.id] = state
    app = create_app(Settings(_env_file=None, inference_mode="fake"))
    with TestClient(app) as client:
        response = client.get(f"/rounds/{state.id}/replay")
    assert response.status_code == 409
    ROUNDS.clear()
