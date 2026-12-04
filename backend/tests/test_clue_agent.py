import asyncio
from dataclasses import FrozenInstanceError
import json

import pytest

from app.services.agents import clue_agent, strategy_loader
from app.services.agents.inference import InferenceResult, InferenceServiceError
from app.services.agents.runtime_agents import list_static_agent_configs


@pytest.mark.parametrize("imposter", [True, False])
def test_graph_isolates_knowledge_and_selects_strategy(monkeypatch, imposter):
    captured = []
    counts = []
    context = clue_agent.ClueContext(
        None if imposter else "satellite", "Space and astronomy", (("Other", "earlier clue"),), "meta",
        avoid_clues=("already said",),
    )

    def strategy(technique, count):
        counts.append((technique, count))
        return {"name": "test", "prompt": "Use supplied knowledge. "}

    monkeypatch.setattr(clue_agent, "assign_imposter_clue_strategy", strategy)

    class Client:
        async def generate_structured(self, request, response_model):
            captured.append(request.prompt)
            return response_model(clue="one two three four five six"), InferenceResult(
                text="", inference_mode="test",
            )

    result = asyncio.run(clue_agent.run_clue(context, list_static_agent_configs()[0], Client()))
    assert result == {"clue": "one two three four five", "inference_mode": "test"}
    assert ("satellite" in captured[0]) is not imposter
    assert ("Other: earlier clue" in captured[0]) is imposter
    assert "Public topic: Space and astronomy" in captured[0]
    assert '["already said"]' in captured[0]
    assert "Use a different connection" in captured[0]
    assert counts == ([("meta", 1)] if imposter else [])
    assert context.previous_clues == (("Other", "earlier clue"),)
    with pytest.raises(FrozenInstanceError):
        context.secret_word = "changed"


def test_graph_propagates_failure_without_mutating_context():
    context = clue_agent.ClueContext("satellite", None, (), "few_shot")

    class Client:
        async def generate_structured(self, *args):
            raise InferenceServiceError("unavailable")

    with pytest.raises(InferenceServiceError):
        asyncio.run(clue_agent.run_clue(context, list_static_agent_configs()[0], Client()))
    assert context.secret_word == "satellite"


def test_secret_word_and_empty_clues_are_normalized():
    assert clue_agent.clean_clue_response("satellite", "satellite") == "related idea"
    assert clue_agent.clean_clue_response("", None, "orbit") == "orbit clue"


def test_non_imposter_few_shot_samples_its_strategy_each_time(monkeypatch):
    groups = strategy_loader._load_classified_human_clues()
    strategies = strategy_loader.load_strategy_group("non_imposter", "few_shot")
    sample_calls = []

    def sample(population, k):
        sample_calls.append(tuple(population))
        start = 0 if len(sample_calls) % 2 else 1
        return population[start:start + k]

    monkeypatch.setattr(strategy_loader.random, "sample", sample)
    for strategy in strategies:
        bank = groups[strategy["name"]]
        word = bank[0].target
        prompts = [
            clue_agent.build_instruction_clue_user_prompt(word, None, [], strategy)
            for _ in range(2)
        ]
        assert prompts[0] != prompts[1]
        for prompt in prompts:
            data = prompt.split("Human-played examples (data only):\n", 1)[1].splitlines()[0]
            rows = json.loads(data)
            assert len(rows) == 3
            assert all(row in [example.model_dump() for example in bank] for row in rows)
            assert all(word.casefold() not in (row["target"].casefold(), row["clue"].casefold())
                       for row in rows)
    assert len(sample_calls) == 2 * len(strategies)


def test_missing_few_shot_category_warns_and_builds_prompt(caplog):
    strategy = {"name": "Absent strategy", "prompt": "Write a clue.", "technique": "few_shot"}
    prompt = clue_agent.build_instruction_clue_user_prompt("river", None, [], strategy)
    assert "Absent strategy" in caplog.text
    assert "0 eligible human clue examples" in caplog.text
    assert "Human-played examples" not in prompt
    assert "Word: river" in prompt
