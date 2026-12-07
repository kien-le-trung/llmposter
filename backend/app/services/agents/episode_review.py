"""Export private episode candidates or smoke-test OpenRouter with synthetic data."""

import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path

import httpx
from sqlalchemy import func, select

from app.core.config import Settings
from app.db.models import DiscussionMessageModel, VoteModel
from app.db.session import SessionLocal
from app.services.agents.debate_episodes import EpisodeJob, annotate


message = DiscussionMessageModel


def completed_agent_messages(statement, since):
    statement = statement.join(VoteModel, (VoteModel.round_id == message.round_id) & (VoteModel.voter_id == "group"))
    statement = statement.where(VoteModel.imposter_won.is_not(None), message.player_id != "human",
                                message.inference_mode.not_in(("human", "fake")))
    return statement.where(message.created_at >= since) if since is not None else statement


def coverage(since) -> None:
    statement = completed_agent_messages(select(func.count(message.id), func.count(message.episode)), since)
    with SessionLocal() as db:
        total, annotated = db.execute(statement).one()
    print(json.dumps(dict(eligible_comments=total, annotated_comments=annotated,
                          coverage=annotated / total if total else None), indent=2))


def export(output: Path, limit: int, since) -> None:
    statement = completed_agent_messages(select(message.id, message.round_id, message.episode), since).where(
        message.episode.is_not(None),
    ).order_by(message.created_at.desc(), message.id).limit(limit)
    with SessionLocal() as db:
        reviewed = []
        for message_id, round_id, episode in db.execute(statement):
            contents = {key: episode[key] for key in (
                "role", "situation_tag", "situation", "assessment", "move", "decision_summary",
            )}
            reviewed.append(dict(approved=False, source_round_id=round_id, source_message_id=message_id, **contents))
    with output.open("x", encoding="utf-8") as file:
        json.dump(reviewed, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"Exported {len(reviewed)} episode candidates")


async def smoke() -> None:
    token = Settings().get_env_value("OPENROUTER_API_KEY")
    if not token:
        raise SystemExit("OPENROUTER_API_KEY is missing")
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            result = await annotate(client, token, EpisodeJob(
                "synthetic", ("synthetic-comment",), "regular", json.dumps({
                    "role": "regular", "recent_messages": [
                        {"source_key": "discussion:1", "text": "Does your clue describe a place or an action?"},
                    ], "comments": [{"ordinal": 1, "text": "It describes an action.", "reply_to": "discussion:1"}],
                }), frozenset({"discussion:1"}), (),
            ))
    except httpx.HTTPStatusError as exc:
        raise SystemExit(f"OpenRouter schema smoke failed (HTTP {exc.response.status_code})") from None
    except (httpx.RequestError, ValueError, IndexError, KeyError, TypeError) as exc:
        raise SystemExit(f"OpenRouter schema smoke failed ({type(exc).__name__})") from None
    print(f"OpenRouter strict-schema smoke passed ({len(result)} episode)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--export", type=Path)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--coverage", action="store_true")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--since", type=datetime.fromisoformat, help="Include comments at or after this ISO-8601 time.")
    args = parser.parse_args()
    if args.since is not None and args.since.tzinfo is None:
        parser.error("--since requires a time zone")
    if args.smoke:
        asyncio.run(smoke())
    elif args.coverage:
        coverage(args.since)
    else:
        if args.limit < 1:
            parser.error("--limit must be positive")
        export(args.export, args.limit, args.since)


if __name__ == "__main__":
    main()
