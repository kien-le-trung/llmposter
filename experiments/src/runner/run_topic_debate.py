"""Run a small public-topic fairness pilot with the live clue, debate, and vote paths."""

import argparse
import asyncio
from collections import Counter
from datetime import UTC, datetime
import json
from pathlib import Path
import random
import re
import sys
from unittest.mock import patch

import httpx
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parents[1]
sys.path[:0] = [str(SRC), str(ROOT / "backend")]

from app.core.config import Settings  # noqa: E402
from app.db.session import Base  # noqa: E402
from app.services import latency  # noqa: E402
from app.services.agents import discussion  # noqa: E402
from app.services.agents.inference import InferenceServiceError  # noqa: E402
from app.services.agents.runtime_agents import list_static_agent_configs  # noqa: E402
from app.services.game import engine  # noqa: E402
from app.services.game.schemas import VoteRequest  # noqa: E402
from app.services.game.state import RoundState  # noqa: E402
from app.services.word_bank import find_word_topic  # noqa: E402
from runner.openrouter_quota import API, GLM_MODEL  # noqa: E402
from runner.run_human_clues import write_json  # noqa: E402

WORDS = ("london", "data", "street", "music", "development", "apple",
         "baseball", "cancer", "mountain", "aircraft")
MAX_REQUESTS_PER_ROUND = 60


class PilotTransport(httpx.AsyncClient):
    """Apply structured response settings only to this experiment."""

    async def post(self, url, **kwargs):
        if len(self.requests) >= MAX_REQUESTS_PER_ROUND:
            raise InferenceServiceError("Pilot request cap reached.")
        payload = kwargs["json"]
        prompt = payload["messages"][-1]["content"]
        schema, _ = json.JSONDecoder().raw_decode(prompt.rsplit("\nJSON schema:\n", 1)[1])
        name = schema["title"]
        if name == "DiscussionVote":
            context, _ = json.JSONDecoder().raw_decode(prompt.split("GAME_CONTEXT:\n", 1)[1])
            schema["properties"]["target_id"]["enum"] = [
                p["id"] for p in context["players"] if p["id"] != context["your_id"]
            ]
        if name != "DebateDecision":
            schema["additionalProperties"] = False
        payload.update(
            max_tokens=2048,
            reasoning={"effort": "low"},
            provider={"require_parameters": True},
            response_format=(
                {"type": "json_object"} if name == "DebateDecision" else
                {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}
            ),
        )
        attempt = {"schema": name, "duplicate_retry": "Your previous attempt repeated" in prompt}
        self.requests.append(attempt)
        try:
            response = await super().post(url, **kwargs)
        except (httpx.RequestError, asyncio.CancelledError) as exc:
            attempt["error"] = type(exc).__name__
            raise
        attempt["http_status"] = response.status_code
        try:
            data = response.json()
            attempt["model"] = data.get("model")
            attempt["cost"] = (data.get("usage") or {}).get("cost")
            choices = data.get("choices") or []
            if choices:
                attempt["finish_reason"] = choices[0].get("finish_reason")
        except (ValueError, TypeError, AttributeError):
            pass
        return response


async def play(case_number, word, topic, imposter_position, agents, rng, sessions, settings, client):
    ids = [agent.id for agent in agents]
    order = rng.sample(ids, len(ids))
    state = RoundState(
        id=f"topic-{case_number:02d}", secret_word=word, topic=topic,
        imposter_player_id=order[imposter_position - 1], status="generating_clues",
        playing_order=order, player_names_by_id=dict(zip(
            order, rng.sample(engine.ROUND_PLAYER_NAMES, len(order)), strict=True,
        )), prompt_technique="few_shot", current_player_index=0, turns=[],
        created_at=datetime.now(UTC), include_human=False,
        discussion_duration_seconds=settings.discussion_duration_seconds,
    )
    engine.ROUNDS[state.id] = state
    client.requests = []
    result = None
    error = None
    try:
        await engine.continue_clue_generation(state.id, agents, settings, http_client=client)
        if state.discussion._expiry_task is not None:
            await state.discussion._expiry_task
        if state.status == "ready_to_vote":
            with sessions() as db:
                result = await engine.vote(state.id, VoteRequest(), db, settings, http_client=client)
    except engine.GameError as exc:
        error = str(exc)
    finally:
        await discussion.shutdown_tasks()
        engine.ROUNDS.pop(state.id, None)
    return {
        "round_id": state.id, "word": word, "topic": topic, "status": state.status,
        "imposter_id": state.imposter_player_id, "imposter_position": imposter_position,
        "players": state.playing_order, "names": state.player_names_by_id,
        "clues": [r.model_dump(mode="json") for turn in state.turns for r in turn.responses],
        "debate": [m.model_dump(mode="json") for m in state.discussion.messages],
        "vote": result.model_dump(mode="json") if result else None,
        "error": error, "requests": client.requests,
    }


def metrics(games):
    finished = [g for g in games if g["vote"] is not None]
    by_seat = {}
    for seat in range(1, 5):
        rows = [g for g in finished if g["imposter_position"] == seat]
        by_seat[str(seat)] = {"completed": len(rows), "caught": sum(not g["vote"]["imposter_won"] for g in rows)}
    def mentions_word(text, word):
        return bool(re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE))
    attempts = [r for game in games for r in game["requests"]]
    return {
        "attempted": len(games), "completed": len(finished),
        "non_imposter_wins": sum(not g["vote"]["imposter_won"] for g in finished),
        "ties": sum(g["vote"]["group_voted_player_id"] is None for g in finished),
        "zero_votes_for_imposter": sum(all(v["voted_for"] != g["imposter_id"]
                                            for v in g["vote"]["agent_votes"]) for g in finished),
        "by_imposter_position": by_seat,
        "published_clues": sum(len(g["clues"]) for g in games),
        "debate_messages": sum(len(g["debate"]) for g in games),
        "rounds_with_debate": sum(bool(g["debate"]) for g in games),
        "secret_mentions": {
            "imposter_clues": sum(mentions_word(c["agent_response"], g["word"]) for g in games
                                   for c in g["clues"] if c["agent_id"] == g["imposter_id"]),
            "imposter_debate": sum(mentions_word(m["text"], g["word"]) for g in games
                                    for m in g["debate"] if m["player_id"] == g["imposter_id"]),
            "non_imposter_debate": sum(mentions_word(m["text"], g["word"]) for g in games
                                        for m in g["debate"] if m["player_id"] != g["imposter_id"]),
        },
        "http_attempts_by_schema": dict(Counter(r["schema"] for r in attempts)),
        "reported_cost_usd": sum(r["cost"] for r in attempts if isinstance(r.get("cost"), (int, float))),
    }


async def run(output, seconds, seed, *, rounds=len(WORDS), transport=None):
    token = "fixture" if transport is not None else Settings(_env_file=None).get_env_value("OPENROUTER_API_KEY")
    if not token:
        raise SystemExit("Set OPENROUTER_API_KEY for the live pilot.")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    random.seed(seed)
    agents = list_static_agent_configs()
    if len(agents) != 4:
        raise RuntimeError("The pilot expects four static AI agents.")
    topics = [find_word_topic(word) for word in WORDS]
    if None in topics:
        raise RuntimeError("Every pilot word must be present in the live corpus.")
    seats = [1, 2, 3, 4] * 2 + [1, 4]
    rng.shuffle(seats)
    cases = list(zip(WORDS, topics, seats, strict=True))[:rounds]
    settings = Settings(
        _env_file=None, inference_mode="remote", agent_config_source="static",
        discussion_duration_seconds=seconds, imposter_clue_rag_enabled=False,
        non_imposter_clue_rag_enabled=False, discussion_max_concurrent_turns=4,
        llm_config={"name": "GLM-5.3", "provider": "openrouter", "model": GLM_MODEL,
                    "chat_url": f"{API}/chat/completions", "max_concurrent_requests": 4},
    )
    db_engine = create_engine(f"sqlite:///{(output / 'pilot.sqlite3').as_posix()}")

    @event.listens_for(db_engine, "connect")
    def sqlite_now(connection, _record):
        connection.create_function("now", 0, lambda: datetime.now(UTC).isoformat(sep=" "))

    Base.metadata.create_all(db_engine)
    sessions = sessionmaker(bind=db_engine, autoflush=False)
    write_json(output / "params.json", {
        "model": GLM_MODEL, "discussion_seconds": seconds, "seed": seed,
        "cases": [{"word": w, "topic": t, "imposter_position": s}
                  for w, t, s in cases],
        "request_cap_per_round": MAX_REQUESTS_PER_ROUND,
    })
    games = []
    latency.configure(output / "events.jsonl", "topic-debate")
    try:
        with patch.object(engine, "SessionLocal", sessions), patch.object(discussion, "SessionLocal", sessions):
            async with PilotTransport(timeout=30, transport=transport,
                                      headers={"Authorization": f"Bearer {token}"}) as client:
                with (output / "games.jsonl").open("w", encoding="utf-8", buffering=1) as stream:
                    for index, (word, topic, seat) in enumerate(cases, 1):
                        game = await play(index, word, topic, seat, agents, rng, sessions, settings, client)
                        games.append(game)
                        stream.write(json.dumps(game, ensure_ascii=False) + "\n")
                        write_json(output / "metrics.json", metrics(games))
                        winner = game["vote"]["round_winner"] if game["vote"] else game["error"] or game["status"]
                        print(f"{index}/{len(cases)} {word}: {len(game['debate'])} debate messages, {winner}", flush=True)
    finally:
        latency.configure(None)
        db_engine.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--discussion-seconds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--rounds", type=int, choices=range(1, len(WORDS) + 1), default=len(WORDS))
    args = parser.parse_args()
    if not 1 <= args.discussion_seconds <= 120:
        parser.error("--discussion-seconds must be between 1 and 120.")
    asyncio.run(run(args.output, args.discussion_seconds, args.seed, rounds=args.rounds))


if __name__ == "__main__":
    main()
