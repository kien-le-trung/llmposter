import asyncio
import json

import httpx
import pytest

from app.core.config import Settings
from app.services.agents import debate_agent as debate
from app.services.agents.clue_agent import ClueContext, run_clue
from app.services.agents.inference import InferenceClient, InferenceRequest, InferenceServiceError
from app.services.agents.runtime_agents import list_static_agent_configs


@pytest.mark.parametrize("native", [False, True])
def test_debate_schema_moves_to_openrouter_body_without_skipping_local_validation(native, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    attempts = []
    result = debate.DebateDecision(own_clue_comment=None, replies=[], memory={})

    def respond(request):
        body = json.loads(request.content)
        attempts.append(body)
        prompt = body["messages"][-1]["content"]
        if native:
            assert "JSON schema:" not in prompt
            assert body["provider"] == {"require_parameters": True}
            assert body["response_format"]["type"] == "json_schema"
            native_format = body["response_format"]["json_schema"]
            assert native_format["name"] == "DebateDecision" and native_format["strict"] is True
            schema = native_format["schema"]
            assert {choice["type"] for choice in schema["properties"]["own_clue_comment"]["anyOf"]} == {"string", "null"}
            for obj in (schema, *schema["$defs"].values()):
                assert obj["additionalProperties"] is False
                assert set(obj["required"]) == set(obj["properties"])
        else:
            assert "JSON schema:" in prompt and "response_format" not in body
        return httpx.Response(200, json={"choices": [{"message": {"content": result.model_dump_json()}}]})

    async def run():
        settings = Settings(_env_file=None, openrouter_strict_gameplay_schema_enabled=native)
        agent = list_static_agent_configs()[0]
        validation_count = 0

        def validate(output):
            nonlocal validation_count
            validation_count += 1
            if validation_count == 1:
                raise ValueError("retry once to verify domain validation")

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            client = InferenceClient(settings, http_client=http_client)
            output, _ = await client.generate_structured(
                InferenceRequest("Debate instructions", agent, prefer_native_schema=True),
                debate.DebateDecision, validate=validate,
            )
        assert output == result and validation_count == 2

    asyncio.run(run())
    assert len(attempts) == 2


def test_unsupported_route_fails_without_downgrading_to_prompt_schema(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    attempts = []

    def respond(request):
        attempts.append(json.loads(request.content))
        return httpx.Response(404)

    async def run():
        settings = Settings(_env_file=None, openrouter_strict_gameplay_schema_enabled=True)
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            with pytest.raises(InferenceServiceError, match="HTTP 404"):
                await InferenceClient(settings, http_client=http_client).generate_structured(
                    InferenceRequest("Debate instructions", list_static_agent_configs()[0], prefer_native_schema=True),
                    debate.DebateDecision,
                )

    asyncio.run(run())
    assert len(attempts) == 1 and "response_format" in attempts[0]


@pytest.mark.parametrize("secret_word", ["satellite", None])
def test_clue_graph_requests_native_schema_for_both_roles(secret_word, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    attempts = []

    def respond(request):
        body = json.loads(request.content)
        attempts.append(body)
        fmt = body["response_format"]["json_schema"]
        assert fmt["name"] == "ClueDecision" and fmt["strict"] is True
        assert fmt["schema"]["required"] == ["clue"]
        prompt = body["messages"][-1]["content"]
        assert "JSON schema:" not in prompt
        assert ("Word: satellite" in prompt) == (secret_word is not None)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"clue":"distant signal"}'}}]})

    async def run():
        settings = Settings(_env_file=None, openrouter_strict_gameplay_schema_enabled=True)
        agent = list_static_agent_configs()[0]
        context = ClueContext(secret_word, "Space and astronomy", (("Other", "radio"),), "few_shot",
                              your_id=agent.id, your_name=agent.name, players=((agent.id, agent.name),))
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            output = await run_clue(context, agent, InferenceClient(settings, http_client=http_client))
        assert output["clue"] == "distant signal"

    asyncio.run(run())
    assert len(attempts) == 1
