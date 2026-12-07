import asyncio
import json
import sys

import httpx
import pytest

from runner import run_clue_rag
from runner.run_clue_rag import JUDGES, ROLES, archived_games, blind_pair, manifest, summarize, word_key
from runner.openrouter_quota import FREE_ROUTER_MODEL


def test_manifest_uses_free_router_and_holds_out_archive_words():
    excluded = {word_key(game["word"]) for _, game in archived_games()}
    pairs = manifest(excluded=excluded)
    assert pairs == manifest(excluded=excluded)
    assert len({p["word"] for p in pairs}) == 25
    assert all(word_key(p["word"]) not in excluded and set(p["order"]) == {"on", "off"} for p in pairs)
    assert sorted(sum(p["seat"] == seat for p in pairs) for seat in (1, 2, 3, 4)) == [6, 6, 6, 7]
    assert {p["model"] for p in pairs} == {FREE_ROUTER_MODEL}


def test_blind_scores_use_pairs_and_zero_disclosed_clues():
    pair = {"word": "walking", "topic": "Getting around", "seed": 17}
    rounds = {
        "off": {"imposter_id": "b", "clues": [
            {"agent_id": "a", "agent_response": "footsteps"},
            {"agent_id": "b", "agent_response": "sidewalk"},
        ]},
        "on": {"imposter_id": "b", "clues": [
            {"agent_id": "a", "agent_response": "walking!"},
            {"agent_id": "b", "agent_response": "trail"},
        ]},
    }
    inputs, key = blind_pair(pair, rounds)
    assert all("arm" not in value and "model" not in value for value in inputs)
    assert all("secret_word" not in value for value in inputs if value["role"] == "imposter")
    ratings = {f"{judge}/{role}": [
        dict(clue_id=clue_id, fit=3, subtlety=3, originality=3)
        for clue_id, value in key.items() if value["role"] == role
    ] for judge in JUDGES for role in ROLES}
    result = summarize({"1": dict(complete=True, model="example", key=key, ratings=ratings)}, resamples=30)
    assert result["complete_rounds"] == 2
    assert result["score"]["regular"]["change_points"] == -75
    assert result["score"]["imposter"]["change_points"] == 0
    assert result["score"]["all"]["change_points"] == -37.5


def test_wait_for_quota_retries_rate_limited_game_and_judge(tmp_path, monkeypatch):
    fixture_response = run_clue_rag.fixture_response
    pending = {"ClueDecision", "Judge"}

    def respond(request):
        if request.url.path.endswith("/chat/completions"):
            prompt = json.loads(request.content)["messages"][-1]["content"]
            schema, _ = json.JSONDecoder().raw_decode(prompt.rsplit("\nJSON schema:\n", 1)[1])
            if schema["title"] in pending:
                pending.remove(schema["title"])
                return httpx.Response(429, headers={"Retry-After": "0"}, json={
                    "error": {"metadata": {"limit_source": "upstream_provider_shared_pool"}},
                })
        return fixture_response(request)

    monkeypatch.setattr(run_clue_rag, "fixture_response", respond)
    assert asyncio.run(run_clue_rag.run(tmp_path, dry_run=True, wait_for_quota=True)) == 0
    state = json.loads((tmp_path / "checkpoint.json").read_text(encoding="utf-8"))
    assert [attempts[0]["phase"] for attempts in state["interrupted"]] == ["ClueDecision", "Judge"]
    assert all(attempts[0]["status"] == 429 for attempts in state["interrupted"])
    assert state["rounds_started"] == 6  # One smoke game, four scored games, one interrupted game.
    assert len(state["pairs"]) == 2
    assert all(pair["complete"] and not pair["failures"] for pair in state["pairs"].values())
    gameplay = [request for pair in state["pairs"].values() for game in pair["rounds"].values()
                for request in game["requests"]]
    assert {row["requested_model"] for row in gameplay} == {FREE_ROUTER_MODEL}
    assert {(row["requested_model"], row["served_model"]) for row in gameplay if row.get("status") == 200} == {
        (FREE_ROUTER_MODEL, "fixture/gameplay:free"),
    }


def test_routed_run_rejects_pinned_checkpoint(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    original = json.dumps({"dry_run": True})
    checkpoint.write_text(original, encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps([{"model": "example/pinned:free"}]), encoding="utf-8")

    with pytest.raises(ValueError, match="Use a fresh --output directory"):
        asyncio.run(run_clue_rag.run(tmp_path, dry_run=True))

    assert checkpoint.read_text(encoding="utf-8") == original


def test_failed_gameplay_and_judging_leave_later_pairs_scored(tmp_path, monkeypatch, capsys):
    fixture_response = run_clue_rag.fixture_response
    play = run_clue_rag.pilot.play
    excluded = {word_key(game["word"]) for _, game in archived_games()}
    pairs = manifest(3, excluded)
    first_word, second_word = (pair["word"] for pair in pairs[:2])
    failed_game = False

    async def play_with_failure(case_number, word, *args):
        nonlocal failed_game
        if case_number != 1 and word == first_word:
            failed_game = True
            return {"round_id": f"topic-{case_number:02d}", "clues": [], "vote": None}
        return await play(case_number, word, *args)

    def respond(request):
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content)
            prompt = body["messages"][-1]["content"]
            if body["model"] == JUDGES[1] and f'"secret_word": "{second_word}"' in prompt:
                return httpx.Response(200, json={"model": JUDGES[1], "usage": {"cost": 0},
                    "choices": [{"message": {"content": None}, "finish_reason": "length"}]})
        return fixture_response(request)

    monkeypatch.setattr(run_clue_rag, "manifest", lambda count, excluded: pairs)
    monkeypatch.setattr(run_clue_rag.pilot, "play", play_with_failure)
    monkeypatch.setattr(run_clue_rag, "fixture_response", respond)
    assert asyncio.run(run_clue_rag.run(tmp_path, dry_run=True, progress=True)) == 1
    live = capsys.readouterr().out
    assert "Pair 1/3 gameplay, RAG" in live and "attempt 2/2" in live
    assert "Pair 2/3 judging regular clues" in live
    assert "[1/3 pairs scored, 2 skipped" in live and "Finished sweep" in live

    checkpoint = tmp_path / "checkpoint.json"
    saved = checkpoint.read_bytes()
    state = json.loads(saved)
    assert failed_game and len(state["pairs"]["1"]["failures"]) == 2
    assert set(state["pairs"]["2"]["rounds"]) == {"on", "off"}
    attempts = state["pairs"]["2"]["pair_failures"][0]["requests"]
    assert [row["validation"] for row in attempts] == ["truncated_output"] * 3
    assert state["pairs"]["3"]["complete"]
    assert state["active_requests"] == [] and not state.get("blocker")
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["complete_pairs"] == 1 and set(metrics["skipped_pairs"]) == {"1", "2"}

    monkeypatch.setattr(sys, "argv", ["run_clue_rag.py", "--output", str(tmp_path), "--progress-only"])
    run_clue_rag.main()
    assert "[1/3 pairs scored, 2 skipped" in capsys.readouterr().out
    assert checkpoint.read_bytes() == saved
