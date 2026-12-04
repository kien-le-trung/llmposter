import argparse
import asyncio
import json

import httpx
import pytest

from app.services.agents.inference import InferenceServiceError
from latency_benchmark.stub import decision
from runner.openrouter_quota import API, FREE_ROUTER_MODEL, GLM_MODEL, INTERVAL_SECONDS, OpenRouterClient, QuotaPaused
from runner.run_human_clues_openrouter import DEFAULT_CASES, GLM_CONDITIONS, run, verify_smoke


class Clock:
    now = 1_780_000_000.0

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.now += seconds


def test_quota_pause_resume_and_clue_only_votes(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-key")
    cases = tmp_path / "cases.json"
    examples = tmp_path / "examples.json"
    cases.write_text(json.dumps([{"secret_word": "saxophone", "imposter_hint": "instrument"}]))
    examples.write_text(json.dumps({"examples_by_word": {"saxophone": [
        {"target": "trumpet", "clue": "fanfare", "rationale": "It announces an entrance."},
        {"target": "piano", "clue": "keys", "rationale": "You press keys to play it."},
    ]}}))
    args = argparse.Namespace(
        cases=cases, examples=examples, output=tmp_path / "run", model=FREE_ROUTER_MODEL,
        smoke_only=False, resume=False, seed=17, trace_requests=True,
    )
    clock = Clock()
    balance = 78
    sends = []

    def respond(request):
        nonlocal balance
        if request.method == "GET":
            assert str(request.url) == f"{API}/key"
            return httpx.Response(200, json={"data": {
                "free_model_daily_requests": {"remaining": balance},
            }})
        assert request.headers["Authorization"] == "Bearer fixture-key"
        body = json.loads(request.content)
        assert body["model"] == args.model
        sends.append(clock())
        balance -= 1
        prompt = body["messages"][-1]["content"]
        if "GAME_CONTEXT:\n" in prompt:
            context, _ = json.JSONDecoder().raw_decode(prompt.split("GAME_CONTEXT:\n", 1)[1])
            assert len(context["clues"]) == 4 and context["discussion"] == []
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(decision(prompt))}}],
        })

    for resume in (False, True):
        args.resume = resume
        if resume:
            clock.now += 86_400
            balance = 1000
        asyncio.run(run(args, transport=httpx.MockTransport(respond), clock=clock, sleep=clock.sleep))
        metrics = json.loads((args.output / "metrics.json").read_text())
        assert metrics["quota"]["http_attempts"] == (34 if resume else 16)
        assert metrics["quota"]["request_cap"] == 58
        assert metrics["matched_comparison"]["completed_pairs"] == int(resume)

    assert all(b - a >= INTERVAL_SECONDS - 0.000001 for a, b in zip(sends, sends[1:]))
    rows = [json.loads(line) for line in (args.output / "games.jsonl").read_text().splitlines()]
    baseline, treatment = [row for row in rows if not row["smoke"]]
    assert baseline["players"] == treatment["players"]
    assert baseline["imposter_id"] == treatment["imposter_id"]
    assert all(len(row["vote"]["agent_votes"]) == 4 for row in rows)
    assert all(row["guess"] == "fixture guess" for row in (baseline, treatment))
    output = capsys.readouterr().out
    assert "Paused for the daily allowance" in output
    assert "Human clue examples (historical data):" in output
    assert "collecting four votes" in output and "HTTP 200" in output
    assert "fixture-key" not in output
    assert (args.output / "blind_ratings.csv").exists()


def test_retry_caps_and_server_backoff():
    clock = Clock()
    sends = []
    state = {"model": FREE_ROUTER_MODEL, "total_attempts": 0, "request_cap": 928}

    def respond(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": {"free_model_daily_requests": {"remaining": 1000}}})
        sends.append(clock())
        if len(sends) == 1:
            return httpx.Response(429, json={"error": {"metadata": {
                "limit_source": "upstream_provider_shared_pool", "headers": {"Retry-After": "12"},
            }}})
        return httpx.Response(503)

    async def model_request(client, agent_id):
        prompt = f'Header\n{{"your_id":"{agent_id}"}}\n{{"title":"ClueDecision"}}'
        return await client.post(f"{API}/chat/completions", json={
            "model": state["model"], "messages": [{"content": prompt}],
        })

    async def exercise():
        async with OpenRouterClient(
            state, lambda: None, clock=clock, sleep=clock.sleep,
            transport=httpx.MockTransport(respond),
        ) as client:
            assert await client.allow_pair(30)
            client.game = {"smoke": False, "requests": []}
            for index in range(6):
                await model_request(client, f"agent-{index}")
                await model_request(client, f"agent-{index}")
                with pytest.raises(InferenceServiceError, match="HTTP attempt cap"):
                    await model_request(client, f"agent-{index}")
            first = client.game["requests"][0]
            assert first["limit_source"] == "upstream_provider_shared_pool"
            assert first["retry_delay_seconds"] == 12
            await model_request(client, "agent-6")
            with pytest.raises(InferenceServiceError, match="Game retry budget"):
                await model_request(client, "agent-6")

    asyncio.run(exercise())
    assert state["total_attempts"] == 13
    assert sends[1] - sends[0] >= 12
    assert state["allowance"]["remaining"] == 987


def test_reserve_boundary_and_provider_daily_rejection():
    clock = Clock()
    state = {"model": FREE_ROUTER_MODEL, "total_attempts": 0, "request_cap": 928}
    remaining = 79

    def respond(request):
        if request.method == "GET":
            return httpx.Response(200, json={
                "data": {"free_model_daily_requests": {"remaining": remaining}},
            })
        return httpx.Response(429, json={"error": {"message": "Rate limit: free models per day"}})

    async def exercise():
        nonlocal remaining
        async with OpenRouterClient(
            state, lambda: None, clock=clock, sleep=clock.sleep,
            transport=httpx.MockTransport(respond),
        ) as client:
            assert not await client.allow_pair(30)
            assert state["total_attempts"] == 0
            clock.now += 86_400
            remaining = 80
            assert await client.allow_pair(30)
            client.game = {"smoke": False, "requests": []}
            for _ in range(2):
                with pytest.raises(QuotaPaused, match="daily allowance"):
                    await client.post(f"{API}/chat/completions", json={
                        "model": state["model"], "messages": [{"content": "Guess the word."}],
                    })

    asyncio.run(exercise())
    assert state["total_attempts"] == 1
    assert state["allowance"]["remaining"] == 79


def test_failed_smoke_reports_clue_phase_and_saves_available_prompt(tmp_path, capsys):
    game = {
        "condition": "current_strategy", "success": False, "failed_phase": "clues",
        "error": "clue HTTP attempt cap reached.", "prompts": {"non_imposter": "fixture prompt"},
        "requests": [{"status_code": 429, "limit_source": "upstream_provider_shared_pool"}] * 2,
    }
    assert verify_smoke(tmp_path, game) is False
    assert "during clues:" in capsys.readouterr().out
    assert (tmp_path / "current_strategy_non_imposter_smoke_prompt.txt").read_text() == "fixture prompt"


def test_glm_matched_comparison_and_schemas(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-key")
    args = argparse.Namespace(
        cases=DEFAULT_CASES, output=tmp_path / "glm", model=GLM_MODEL,
        smoke_only=False, resume=False, seed=0,
    )
    checked = []

    def respond(request):
        assert request.method == "POST"
        payload = json.loads(request.content)
        assert payload["model"] == GLM_MODEL
        fmt = payload["response_format"]["json_schema"]
        assert fmt["strict"] and not fmt["schema"]["additionalProperties"]
        field, = fmt["schema"]["required"]
        prompt = payload["messages"][-1]["content"]
        reply = decision(prompt)
        if field == "target_id":
            context, _ = json.JSONDecoder().raw_decode(prompt.split("GAME_CONTEXT:\n", 1)[1])
            assert context["discussion"] == []
            assert context["your_id"] not in fmt["schema"]["properties"][field]["enum"]
            assert reply[field] in fmt["schema"]["properties"][field]["enum"]
        assert reply.keys() == {field}
        checked.append(field)
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

    asyncio.run(run(args, transport=httpx.MockTransport(respond)))
    metrics = json.loads((args.output / "metrics.json").read_text())
    assert metrics["quota"]["http_attempts"] == 198
    assert metrics["matched_comparison"]["completed_pairs"] == 10
    assert all(metrics[condition]["completed"] == 10 for condition in GLM_CONDITIONS)
    assert checked.count("guess") == 22
    assert (args.output / "blind_ratings.csv").exists()
