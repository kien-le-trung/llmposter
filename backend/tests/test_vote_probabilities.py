import asyncio
from collections import Counter
import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.services.agents.runtime_agents import list_static_agent_configs
from app.services.agents.inference import InferenceClient, InferenceResult, InferenceServiceError
from app.services.voting import voting
from app.services.voting.probabilities import CachedBallot


@pytest.mark.parametrize("raw", [
    '{"probabilities":{"human":1}}',
    '{"probabilities":{"human":0.5,"agent-b":0.5,"voter":0}}',
    '{"probabilities":{"human":0.2,"human":0.5,"agent-b":0.5}}',
    '{"probabilities":{"human":-0.5,"agent-b":1.5}}',
    '{"probabilities":{"human":NaN,"agent-b":0}}',
    '{"probabilities":{"human":"0.5","agent-b":0.5}}',
    '{"probabilities":{"human":0.4,"agent-b":0.5}}',
])
def test_probability_ballot_rejects_invalid_shape_or_total(raw):
    ballot = voting._probability_ballot_model(("human", "agent-b"))
    with pytest.raises(ValueError):
        voting._validate_probabilities(ballot.model_validate_json(raw))


def test_vote_ties_are_reproducible_and_low_scores_cannot_win():
    scores = {"human": 0.45, "agent-b": 0.45, "agent-c": 0.1}
    target = voting._pick_probability_target(scores, "round-id", "voter")
    assert target in {"human", "agent-b"}
    assert voting._pick_probability_target(dict(reversed(list(scores.items()))), "round-id", "voter") == target
    ballot = voting._probability_ballot_model(("human", "agent-b"))
    with pytest.raises(ValidationError):
        ballot.model_validate_json('{"probabilities":{"human":0.5,"agent-b":0.5}, "extra":true}')
    voting._validate_probabilities(ballot.model_validate_json('{"probabilities":{"human":0.59,"agent-b":0.4}}'))


@pytest.mark.parametrize("include_human", [True, False])
def test_native_ballots_resolve_to_single_votes_and_retry_bad_sums(monkeypatch, include_human):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    agents = list_static_agent_configs()
    ids = [agent.id for agent in agents] + (["human"] if include_human else [])
    imposter = agents[0].id
    state = SimpleNamespace(id="round", playing_order=ids, player_names_by_id={pid: pid for pid in ids},
                            imposter_player_id=imposter, topic="Orbit", secret_word="satellite", turns=[],
                            discussion=SimpleNamespace(messages=[]))
    attempts = Counter()

    def respond(request):
        body = json.loads(request.content)
        prompt = body["messages"][-1]["content"]
        assert "JSON schema:" not in prompt
        context, _ = json.JSONDecoder().raw_decode(prompt.split("GAME_CONTEXT:\n", 1)[1])
        voter = context["your_id"]
        assert ("your_word" in context) == (voter != imposter)
        eligible = set(ids) - {voter}
        schema = body["response_format"]["json_schema"]
        assert body["provider"]["require_parameters"] and schema["strict"]
        fields = schema["schema"]["$defs"]["PlayerProbabilities"]
        assert set(fields["required"]) == eligible and not fields["additionalProperties"]
        attempts[voter] += 1
        choice = imposter if voter != imposter else agents[1].id
        scores = {pid: 0 for pid in eligible}
        scores[choice] = 1 if attempts[voter] == 2 else 0.5
        return httpx.Response(200, json={"choices": [{"message": {
            "content": json.dumps({"probabilities": scores}),
        }}]})

    async def run():
        settings = Settings(_env_file=None, vote_probabilities_enabled=True, openrouter_strict_gameplay_schema_enabled=True)
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            return await voting.submit_round_vote(state, agents, agents[2] if include_human else None,
                                                  settings, http_client=http_client)

    result = asyncio.run(run())
    assert result.group_voted_player_id == imposter and result.round_winner == "players"
    assert sum(vote.votes for vote in result.vote_counts) == len(ids)
    assert all(count == 2 for count in attempts.values()) and len(attempts) == len(agents)
    assert all("probabilities" not in vote for vote in result.model_dump()["agent_votes"])


def test_partial_cache_votes_only_for_missing_agents_and_survives_retry(monkeypatch):
    agents = list_static_agent_configs()
    ids = [agent.id for agent in agents]
    names = {pid: pid for pid in ids}
    imposter, next_id, ready, broken = ids

    def scores(voter):
        target = next_id if voter == imposter else imposter
        return {pid: float(pid == target) for pid in ids if pid != voter}

    cache = {pid: CachedBallot(scores(pid), 0, "cached") for pid in (imposter, next_id)}
    state = SimpleNamespace(id="round", playing_order=ids, player_names_by_id=names, imposter_player_id=imposter,
                            topic="Orbit", secret_word="satellite", turns=[],
                            discussion=SimpleNamespace(messages=[], _vote_ballots=cache))
    attempts = Counter()

    async def generate(self, request, response_model, validate):
        voter = request.agent.id
        attempts[voter] += 1
        if voter == broken and attempts[voter] == 1:
            raise InferenceServiceError("Fixture provider failure")
        decision = response_model.model_validate({"probabilities": scores(voter)})
        validate(decision)
        return decision, InferenceResult(text="", inference_mode="fallback")

    async def run():
        settings = Settings(_env_file=None, vote_probabilities_enabled=True)
        monkeypatch.setattr(InferenceClient, "generate_structured", generate)
        with pytest.raises(InferenceServiceError):
            await voting.submit_round_vote(state, agents, None, settings)
        assert set(cache) == {imposter, next_id, ready}
        result = await voting.submit_round_vote(state, agents, None, settings)
        assert result.group_voted_player_id == imposter
        assert attempts == {ready: 1, broken: 2}

        def cannot_start_client(*args, **kwargs):
            pytest.fail("A fully cached tally must not start an inference client")

        monkeypatch.setattr(voting, "InferenceClient", cannot_start_client)
        assert await voting.submit_round_vote(state, agents, None, settings) == result

    asyncio.run(run())
