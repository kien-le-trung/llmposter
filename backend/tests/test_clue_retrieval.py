import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings
from app.db.models import ImposterClueExampleModel, NonImposterClueExampleModel, VoteModel
from app.db.session import Base
from app.services.agents import clue_agent, clue_retrieval
from app.services.agents.inference import EMBEDDING_DIMENSIONS, InferenceClient
from app.services.agents.runtime_agents import list_static_agent_configs
from app.services.game import engine as game_engine
from app.services.game.engine import generate_agent_clue
from app.services.game.schemas import AgentTurnResponse
from app.services.game.state import RoundState


def vector(x, y):
    return [x, y] + [0] * (EMBEDDING_DIMENSIONS - 2)


@pytest.fixture
def sessions(monkeypatch):
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    sessions = sessionmaker(engine)
    monkeypatch.setattr(clue_retrieval, "SessionLocal", sessions)
    with sessions.begin() as db:
        for round_id, hint, earlier, clue, won in [
            ("opening", "beverage", [], "warm ceramic mug", True),
            ("later", "hot drinks", ["paper filter", "early commute"], "countertop brewing ritual", True),
            ("losing", "hot drinks", [], "losing decoy phrase", False),
        ]:
            db.add(ImposterClueExampleModel(
                round_id=round_id, hint=hint, previous_clues=earlier,
                clue=clue, is_opening=not earlier,
            ))
            db.add(VoteModel(
                id=f"vote-{round_id}", round_id=round_id, voter_id="group",
                voter_name="Group", imposter_won=won,
            ))
    yield sessions
    engine.dispose()


@pytest.mark.parametrize(("hint", "earlier", "expected"), [
    ("hot drinks", [], "warm ceramic mug"),
    ("beverage", ["morning ritual", "foamy top"], "countertop brewing ritual"),
], ids=["opening", "later"])
def test_retrieved_examples_in_outgoing_prompt(sessions, monkeypatch, hint, earlier, expected):
    monkeypatch.setenv("GEMINI_API_KEY", "fixture-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-key")
    strategy = clue_agent.assign_imposter_clue_strategy("meta", len(earlier))
    monkeypatch.setattr(clue_agent, "assign_imposter_clue_strategy", lambda *_: strategy)
    prompts = []
    embed_inputs = []
    fail_embedding = False

    def respond(request):
        body = json.loads(request.content)
        if request.url.path.endswith(":batchEmbedContents"):
            contexts = [
                json.loads(item["content"]["parts"][0]["text"]) for item in body["requests"]
            ]
            embed_inputs.extend(contexts)
            if fail_embedding:
                return httpx.Response(503)
            vectors = [
                vector(0.8, 0.6) if not context["previous_clues"] and context["hint"] == "beverage"
                else vector(1, 0)
                for context in contexts
            ]
            return httpx.Response(200, json={"embeddings": [{"values": v} for v in vectors]})
        prompts.append(body["messages"][-1]["content"])
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"clue":"quiet kitchen routine"}'}}],
        })

    async def run():
        nonlocal fail_embedding
        settings = Settings(
            _env_file=None, imposter_clue_rag_enabled=True, inference_mode="remote",
        )
        agent = list_static_agent_configs()[0]
        state = SimpleNamespace(
            id="live-round", imposter_player_id=agent.id, topic=hint,
            secret_word="hidden fixture word", prompt_technique="meta",
            player_names_by_id={agent.id: "Riley", "other": "Morgan"},
            playing_order=[agent.id, "other"],
        )
        previous = [
            AgentTurnResponse(
                agent_id="other", agent_name="Morgan", agent_response=clue, inference_mode="test",
            )
            for clue in earlier
        ]
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as transport:
            client = InferenceClient(settings, http_client=transport)
            assert await clue_retrieval.index_clue_examples(client) == 2
            assert await clue_retrieval.index_clue_examples(client) == 0
            assert len(embed_inputs) == 2
            with sessions.begin() as db:
                losing = db.get(ImposterClueExampleModel, "losing")
                assert losing.embedding is None
                # A stale vector from before an outcome correction must still be excluded.
                losing.embedding = vector(1, 0)
                losing.embedding_model = settings.embedding_model_name
            await generate_agent_clue(state, agent, previous, client=client)
            assert embed_inputs[-1] == {"hint": hint, "previous_clues": earlier}
            settings.imposter_clue_rag_enabled = False
            await generate_agent_clue(state, agent, previous, client=client)
            assert len(embed_inputs) == 3
            fail_embedding = True
            settings.imposter_clue_rag_enabled = True
            await generate_agent_clue(state, agent, previous, client=client)

    asyncio.run(run())
    prompt, baseline, fallback = prompts
    assert baseline == fallback
    assert "Retrieved historical imposter examples" not in baseline
    assert "hidden fixture word" not in prompt
    assert "losing decoy phrase" not in prompt
    assert f"Current round:\nPublic topic: {hint}" in prompt
    historical, current = prompt.split("Current round:", 1)
    examples = json.loads(historical.split("data only):\n", 1)[1].splitlines()[0])
    assert examples == [{
        "hint": "hot drinks" if earlier else "beverage",
        "previous_clues": ["paper filter", "early commute"] if earlier else [],
        "clue": expected,
    }]
    assert all(clue in current for clue in earlier)
    print(f"\n--- {'Later' if earlier else 'Opening'} imposter prompt ---\n{prompt}")


@pytest.mark.parametrize(("word", "historical", "clue", "regular_count"), [
    ("saxophone", "trumpet", "bright brass fanfare", 1),
    ("lantern", "candle", "flickering bedside glow", 2),
], ids=["similar-word", "shared-lookup"])
def test_non_imposter_examples_in_outgoing_prompt(
    sessions, monkeypatch, word, historical, clue, regular_count,
):
    monkeypatch.setenv("GEMINI_API_KEY", "fixture-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-key")
    monkeypatch.setattr(game_engine, "SessionLocal", sessions)
    monkeypatch.setattr(game_engine.chat, "ensure_discussion_tasks", lambda *_args, **_kwargs: None)
    strategy = {"name": "fixture", "prompt": "Choose an indirect but recognizable association.\n"}
    monkeypatch.setattr(clue_agent, "assign_non_imposter_clue_strategy", lambda _: strategy)
    agents = list_static_agent_configs()[:regular_count + 1]
    imposter, *regulars = agents
    prompts = {}
    embedding_inputs = []
    fail_embedding = False

    with sessions.begin() as db:
        db.add(NonImposterClueExampleModel(
            round_id="losing", player_id="decoy", secret_word=word, clue="wrong outcome clue",
        ))
        for player_id, example_clue in [("a", clue), ("b", "second same round clue")]:
            db.add(NonImposterClueExampleModel(
                round_id="regular-win", player_id=player_id,
                secret_word=historical, clue=example_clue,
            ))
        db.add(VoteModel(
            id="regular-win-group", round_id="regular-win", voter_id="group",
            voter_name="Group", imposter_won=False,
        ))
        # The shared fixture labels this round as an imposter loss. Flip the result
        # so the regular-player decoy is ineligible and its imposter example is eligible.
        db.get(VoteModel, "vote-losing").imposter_won = True

    def respond(request):
        body = json.loads(request.content)
        if request.url.path.endswith(":batchEmbedContents"):
            texts = [item["content"]["parts"][0]["text"] for item in body["requests"]]
            embedding_inputs.extend(texts)
            if fail_embedding and word in texts:
                return httpx.Response(503)
            return httpx.Response(200, json={"embeddings": [
                {"values": vector(0.8, 0.6) if text == historical else vector(1, 0)}
                for text in texts
            ]})
        prompt = body["messages"][-1]["content"]
        agent_id = json.loads(prompt.splitlines()[1])["your_id"]
        prompts[agent_id] = prompt
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps({"clue": f"quiet fixture {agent_id[-1]}"})}}],
        })

    async def generate(round_id, settings, transport):
        current = RoundState(
            id=round_id, secret_word=word, imposter_hint="visible hint",
            imposter_player_id=imposter.id, status="generating_clues",
            playing_order=[agent.id for agent in agents],
            player_names_by_id={agent.id: agent.name for agent in agents},
            prompt_technique="meta", current_player_index=0, turns=[], created_at=datetime.now(UTC),
        )
        await game_engine._run_clue_generation(current, agents, settings, http_client=transport)
        assert current.status == "discussion"

    async def run():
        nonlocal fail_embedding
        settings = Settings(
            _env_file=None, non_imposter_clue_rag_enabled=True,
            imposter_clue_rag_enabled=True, inference_mode="remote",
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as transport:
            client = InferenceClient(settings, http_client=transport)
            assert await clue_retrieval.index_non_imposter_examples(client) == 2
            assert await clue_retrieval.index_non_imposter_examples(client) == 0
            assert embedding_inputs == [historical]
            assert await clue_retrieval.index_clue_examples(client) == 3
            with sessions.begin() as db:
                losing = db.get(NonImposterClueExampleModel, ("losing", "decoy"))
                assert losing.embedding is None
                losing.embedding = vector(1, 0)
                losing.embedding_model = settings.embedding_model_name

            await generate("rag-round", settings, transport)
            assert embedding_inputs.count(word) == 1
            assert "Retrieved historical imposter examples" in prompts[imposter.id]
            assert historical not in prompts[imposter.id]
            assert "Retrieved historical non-imposter examples" not in prompts[imposter.id]
            for agent in regulars:
                prompt = prompts[agent.id]
                block, current = prompt.split("Current round:", 1)
                examples = json.loads(block.split("data only):\n", 1)[1].splitlines()[0])
                assert examples == [{"secret_word": historical, "clue": clue}]
                assert f"Word: {word}" in current
                assert "wrong outcome clue" not in prompt and "losing decoy phrase" not in prompt
            print(f"\n--- Non-imposter prompt for {word} ---\n{prompts[regulars[0].id]}")
            with sessions() as db:
                assert db.get(NonImposterClueExampleModel, ("rag-round", imposter.id)) is None
                for agent in regulars:
                    row = db.get(NonImposterClueExampleModel, ("rag-round", agent.id))
                    assert row.secret_word == word and row.clue == f"quiet fixture {agent.id[-1]}"

            settings.non_imposter_clue_rag_enabled = False
            await generate("baseline-round", settings, transport)
            baseline = {agent.id: prompts[agent.id] for agent in regulars}
            assert embedding_inputs.count(word) == 1
            settings.non_imposter_clue_rag_enabled = True
            fail_embedding = True
            await generate("fallback-round", settings, transport)
            assert embedding_inputs.count(word) == 2
            assert {agent.id: prompts[agent.id] for agent in regulars} == baseline

    asyncio.run(run())
