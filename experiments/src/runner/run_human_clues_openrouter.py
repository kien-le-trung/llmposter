"""Compare clue prompts with immediate voting on OpenRouter."""

import argparse
import asyncio
from dataclasses import asdict
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import random
import sys
from time import sleep as pause
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parents[1]
for directory in (SRC, ROOT / "backend"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from app.core.config import HumanClueExample, Settings  # noqa: E402
from app.services.agents.inference import InferenceClient, InferenceServiceError  # noqa: E402
from app.services.agents import clue_agent  # noqa: E402
from app.services.agents.runtime_agents import list_static_agent_configs  # noqa: E402
from app.services.agents.strategy_loader import (  # noqa: E402
    _imposter_strategy_weights_for_previous_clues, load_strategy_group,
)
from app.services.game.engine import ROUND_PLAYER_NAMES, generate_agent_clue  # noqa: E402
from app.services.game.schemas import TurnResponse  # noqa: E402
from app.services.game.state import RoundState  # noqa: E402
from app.services.voting.voting import submit_round_vote  # noqa: E402
from runner.dataset_loader import load_cases  # noqa: E402
from runner.openrouter_quota import API, FREE_ROUTER_MODEL, GLM_MODEL, OpenRouterClient  # noqa: E402
from runner.run_human_clues import (  # noqa: E402
    CONDITIONS, HUMAN_MARKER, guess_secret, load_frozen_examples, rating_pairs, summary, write_json,
)

DEFAULT_CASES = ROOT / "experiments/datasets/standard_benchmark.json"
GLM_CONDITIONS = ("zero_shot", "few_shot_human")
GLM_HUMAN_MARKER = "Human-played examples (data only):"


def round_state(case, agents, round_id, seed):
    rng = random.Random(f"{seed}:{case.case_id}:{case.secret_word}:{case.imposter_hint}")
    ids = [agent.id for agent in agents]
    order = rng.sample(ids, len(ids))
    return RoundState(
        id=round_id, secret_word=case.secret_word, imposter_hint=case.imposter_hint,
        imposter_player_id=rng.choice(ids), status="generating_clues", playing_order=order,
        player_names_by_id=dict(zip(ids, rng.sample(ROUND_PLAYER_NAMES, len(ids)), strict=True)),
        prompt_technique="few_shot", current_player_index=0, turns=[],
        created_at=datetime.now(UTC), include_human=False,
    )


async def play(client, settings, case, agents, condition, game_id, seed, smoke, progress):
    state = round_state(case, agents, game_id, seed)
    glm = settings.llm_config.model == GLM_MODEL
    if glm:
        technique = "zero_shot" if condition == "zero_shot" else "few_shot"
        strategies = load_strategy_group("non_imposter", technique)
        rng = random.Random(f"{seed}:{case.case_id}:strategies")
        assigned = {pid: rng.choice(strategies) for pid in state.playing_order if pid != state.imposter_player_id}
        weights = _imposter_strategy_weights_for_previous_clues(state.playing_order.index(state.imposter_player_id))
        candidates = [s for s in load_strategy_group("imposter", "few_shot") if weights.get(s["name"], 0)]
        assigned[state.imposter_player_id] = rng.choices(
            candidates, weights=[weights[s["name"]] for s in candidates], k=1,
        )[0]
    game = {
        "condition": condition, "case_id": case.case_id, "word": case.secret_word,
        "hint": case.imposter_hint, "repetition": 0, "round_id": game_id, "success": False,
        "status": "running", "error": None, "smoke": smoke, "clues": [], "guess": None,
        "players": [{"id": pid, "name": state.player_names_by_id[pid]} for pid in state.playing_order],
        "imposter_id": state.imposter_player_id, "vote": None, "requests": [],
    }
    if smoke:
        game["prompts"] = {}
    if glm:
        game["strategies"] = {pid: strategy["name"] for pid, strategy in assigned.items()}
    client.checkpoint["games"][game_id] = game
    client.game = game
    client.persist()
    inference = InferenceClient(settings, http_client=client)
    by_id = {agent.id: agent for agent in agents}
    responses = []
    phase = "clues"
    try:
        progress(f"{game_id}: generating {len(state.playing_order)} clues.")
        for player_id in state.playing_order:
            if glm:
                # The standalone runner generates one clue at a time.
                assign = ("assign_imposter_clue_strategy" if player_id == state.imposter_player_id
                          else "assign_non_imposter_clue_strategy")
                with patch.object(clue_agent, assign, return_value=assigned[player_id]):
                    response = await generate_agent_clue(state, by_id[player_id], responses, client=inference)
            else:
                response = await generate_agent_clue(state, by_id[player_id], responses, client=inference)
            responses.append(response)
            game["clues"].append(response.model_dump())
            progress(f"{game_id}: clue {len(responses)}/{len(state.playing_order)} ready.")
        state.turns = [TurnResponse(
            id=f"{game_id}:clues", sequence=1, user_prompt="Give your clue now.",
            responses=responses, created_at=state.created_at,
        )]
        state.status = "ready_to_vote"
        phase = "vote"
        progress(f"{game_id}: collecting four votes.")
        vote = await submit_round_vote(state, agents, None, settings, http_client=client)
        game.update(vote=vote.model_dump(), status="complete", success=True)
        client.persist()
        if glm or not smoke:
            phase = "guess"
            progress(f"{game_id}: checking secret-word leakage.")
            game["guess"] = await guess_secret(
                client, API, settings.llm_config.model, case.imposter_hint,
                [response.agent_response for response in responses],
            )
    except InferenceServiceError as exc:
        game["error"] = client.pause_reason or str(exc)
        if glm and exc.__cause__ is not None:
            game["error_cause"] = str(exc.__cause__)
        game["failed_phase"] = phase
        if not game["success"]:
            game["status"] = "failed"
    finally:
        client.game = None
        client.persist()
    return game


def verify_smoke(output, game, *, glm=False):
    for role, prompt in game["prompts"].items():
        path = output / f"{game['condition']}_{role}_smoke_prompt.txt"
        path.write_text(prompt, encoding="utf-8")
    if (not game["success"] or len(game["vote"]["agent_votes"]) != 4
            or (glm and game["guess"] is None)):
        phase = game.get("failed_phase", "unknown")
        detail = game.get("error") or ("No usable secret guess." if game["success"] else "Fewer than four valid votes.")
        attempts = game["requests"]
        statuses = ", ".join(str(attempt.get("status_code", attempt.get("error", "no response")))
                             for attempt in attempts)
        sources = ", ".join(dict.fromkeys(attempt["limit_source"] for attempt in attempts
                                          if "limit_source" in attempt))
        provider_detail = f" HTTP attempts: {statuses}." if statuses else ""
        if sources:
            provider_detail += f" Rate-limit source: {sources}."
        print(
            f"Skipping failed {game['condition']} smoke game during {phase}: "
            f"{detail}{provider_detail} See {output / 'games.jsonl'}. Continuing.",
            flush=True,
        )
        return False
    regular = game["prompts"]["non_imposter"]
    imposter = game["prompts"]["imposter"]
    marker, treatment = (GLM_HUMAN_MARKER, "few_shot_human") if glm else (HUMAN_MARKER, "human_examples")
    if (marker in regular) != (game["condition"] == treatment) or marker in imposter:
        raise RuntimeError("The smoke prompts did not respect the experiment condition and roles.")
    if glm and marker in regular:
        examples = json.loads(regular.split(marker + "\n", 1)[1].splitlines()[0])
        if len(examples) != 3:
            raise RuntimeError("Expected three sampled human examples in the smoke prompt.")
    print(f"\n--- {game['condition']} outgoing smoke prompt ---\n{regular}", flush=True)
    return True


def save_results(output, checkpoint, *, export_ratings):
    glm = checkpoint["model"] == GLM_MODEL
    conditions = GLM_CONDITIONS if glm else CONDITIONS
    games = list(checkpoint["games"].values())
    measured = [game for game in games if not game["smoke"]]
    with (output / "games.jsonl").open("w", encoding="utf-8") as stream:
        for game in games:
            stream.write(json.dumps(game, ensure_ascii=False) + "\n")
    metrics = summary(measured, conditions=conditions, clue_length=(1, 3) if glm else (2, 5))
    pairs = {}
    for game in measured:
        pairs.setdefault(game["case_id"], {})[game["condition"]] = game
    paired = [pair for pair in pairs.values() if len(pair) == 2]
    valid = [pair for pair in paired if all(game["success"] for game in pair.values())]
    for values in metrics.values():
        values["clue_only_non_imposter_win_rate"] = values.pop("imposter_detection_rate")
    wins = {
        condition: sum(pair[condition]["vote"]["imposter_won"] is False for pair in valid)
        for condition in conditions
    }
    metrics["matched_comparison"] = {
        "completed_pairs": len(valid),
        "pairs_excluded_for_game_failure": len(paired) - len(valid),
        "in_progress_pairs": len(pairs) - len(paired),
        "win_rates": {condition: count / len(valid) if valid else None
                      for condition, count in wins.items()},
        ("few_shot_minus_zero_shot_win_rate" if glm else "human_minus_current_win_rate"): (
            (wins[conditions[1]] - wins[conditions[0]]) / len(valid) if valid else None
        ),
    }
    metrics["quota"] = {
        "http_attempts": checkpoint["total_attempts"],
        "request_cap": checkpoint["request_cap"],
        "last_daily_allowance": checkpoint.get("allowance"),
    }
    if glm:
        costs = [row["cost"] for game in games for row in game["requests"] if "cost" in row]
        metrics["quota"]["reported_cost_usd"] = sum(costs)
        metrics["quota"]["attempts_with_reported_cost"] = len(costs)
    write_json(output / "metrics.json", metrics)
    if export_ratings and not (output / "blind_ratings.csv").exists():
        rating_pairs(output, [game for pair in valid for game in pair.values()], conditions=conditions)


def load_checkpoint(output, params, resume):
    path = output / "checkpoint.json"
    if resume:
        if json.loads((output / "params.json").read_text(encoding="utf-8")) != params:
            raise ValueError("Resume requires the original model, cases, examples, and options.")
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        for game in checkpoint["games"].values():
            if game["status"] == "running":
                game.update(status="failed", error="Interrupted before voting completed.")
        return checkpoint
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "params.json", params)
    return {
        "model": params["model"],
        "request_cap": (30 if params["model"] == GLM_MODEL else 28)
        + (0 if params["smoke_only"] else 30 * len(params["cases"])),
        "total_attempts": 0,
        "games": {},
    }


async def run(args, *, transport=None, clock=None, sleep=None):
    glm = args.model == GLM_MODEL
    if not glm and args.model != FREE_ROUTER_MODEL:
        raise ValueError(f"Use {GLM_MODEL} or {FREE_ROUTER_MODEL}.")
    token = os.environ.get("OPENROUTER_API_KEY")
    if glm and not token:
        token = Settings(_env_file=None).get_env_value("OPENROUTER_API_KEY")
    if not token:
        raise ValueError("Set OPENROUTER_API_KEY in the process environment.")
    cases = load_cases(args.cases)
    conditions = GLM_CONDITIONS if glm else CONDITIONS
    if glm:
        if len({case.secret_word.casefold() for case in cases}) < 11:
            raise ValueError("GLM needs 10 distinct measured cases and one separate smoke case.")
        cases = list({case.secret_word.casefold(): case for case in cases}.values())
        smoke_case, *cases = random.Random(args.seed).sample(cases, 11)
        artifact = None
    else:
        if args.examples is None:
            raise ValueError("--examples is required for the legacy free-router experiment.")
        artifact = load_frozen_examples(args.examples, cases)
        smoke_case = cases[0]
    agents = list_static_agent_configs()
    if len(agents) != 4:
        raise ValueError("The clue experiment budget assumes exactly four static AI agents.")
    params = {
        "model": args.model, "cases": [asdict(case) for case in cases],
        "frozen_examples": artifact, "agents": [asdict(agent) for agent in agents],
        "seed": args.seed, "smoke_only": args.smoke_only,
    }
    if glm:
        params.update(smoke_case=asdict(smoke_case), conditions=list(conditions))
    output = args.output.resolve()
    checkpoint = load_checkpoint(output, params, args.resume)

    def persist():
        path = output / "checkpoint.tmp"
        with path.open("w", encoding="utf-8") as stream:
            json.dump(checkpoint, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        # On Windows an observer reading the checkpoint can briefly block replacement.
        for attempt in range(5):
            try:
                path.replace(output / "checkpoint.json")
                break
            except PermissionError:
                if attempt == 4:
                    raise
                pause(0.05 * (attempt + 1))

    persist()
    llm_config = {
        "name": "OpenRouter clue experiment", "model": args.model, "provider": "openrouter",
        "chat_url": f"{API}/chat/completions", "api_key_env": None if glm else "OPENROUTER_API_KEY",
        "min_max_tokens": 128, "structured_max_tokens": 1024, "max_concurrent_requests": 1,
    }
    settings = {condition: Settings(
        _env_file=None, llm_config=llm_config, inference_mode="remote",
        imposter_clue_rag_enabled=False, non_imposter_clue_rag_enabled=False,
    ) for condition in conditions}
    if artifact is not None:
        settings["human_examples"]._human_clue_examples = {
            key: tuple(HumanClueExample.model_validate(example) for example in examples)
            for key, examples in artifact["examples_by_word"].items()
        }
    options = {"transport": transport, "timeout": 60, "headers": {"Authorization": f"Bearer {token}"}}
    trace_requests = getattr(args, "trace_requests", False)
    verbose = getattr(args, "verbose", False) or trace_requests

    def progress(message):
        if verbose:
            print(message, flush=True)

    if trace_requests:
        options["trace"] = progress
    if clock is not None:
        options["clock"] = clock
    if sleep is not None:
        options["sleep"] = sleep
    batches = [("smoke", smoke_case, conditions, True)]
    if not args.smoke_only:
        batches.extend(
            (f"case-{index}", case, conditions if index % 2 == 0 else conditions[::-1], False)
            for index, case in enumerate(cases)
        )
    try:
        async with OpenRouterClient(checkpoint, persist, **options) as client:
            progress(f"Model {args.model}. Output directory: {output}.")
            for prefix, case, order, smoke in batches:
                smoke_valid = True
                pending = [condition for condition in order
                           if f"{prefix}:{condition}" not in checkpoint["games"]]
                if pending and not await client.allow_pair(len(pending) * (14 if smoke and not glm else 15)):
                    print("Paused for the daily allowance. Continue with --resume after the UTC reset.")
                    return
                if pending:
                    remaining = "" if glm else f" Daily requests remaining: {client.remaining}."
                    progress(f"{prefix}: {', '.join(pending)}.{remaining}")
                for condition in order:
                    game_id = f"{prefix}:{condition}"
                    game = checkpoint["games"].get(game_id)
                    if game is None:
                        game = await play(
                            client, settings[condition], case, agents, condition, game_id, args.seed, smoke,
                            progress,
                        )
                    if client.pause_reason:
                        print(f"Paused: {client.pause_reason} Continue with --resume when available.")
                        return
                    if smoke:
                        smoke_valid = verify_smoke(output, game, glm=glm) and smoke_valid
                    else:
                        if game["success"]:
                            print(f"{condition} {case.case_id}: complete", flush=True)
                        else:
                            print(
                                f"Skipping failed {condition} {case.case_id} "
                                f"during {game.get('failed_phase', 'unknown')}: {game.get('error')}. "
                                "Continuing.",
                                flush=True,
                            )
                if glm and smoke and not smoke_valid:
                    raise SystemExit("GLM smoke failed. Measured games were withheld.")
    finally:
        measured = [game for game in checkpoint["games"].values() if not game["smoke"]]
        save_results(output, checkpoint, export_ratings=len(measured) == 2 * len(cases))
    failed = [game for game in checkpoint["games"].values() if not game["success"]]
    if failed:
        print(
            f"Finished with {len(failed)} failed or skipped games. "
            "See games.jsonl and metrics.json for excluded pairs and results.",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(GLM_MODEL, FREE_ROUTER_MODEL), default=GLM_MODEL)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--examples", type=Path, help="Frozen examples for the legacy free-router run.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print game and phase progress.")
    parser.add_argument("--trace-requests", action="store_true", help="Print progress and HTTP attempts.")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
