"""Compare single-target and probability ballots on the same recorded debates."""

import argparse
import asyncio
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
import json
from math import ceil
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace

import httpx

SOURCE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SOURCE), str(SOURCE.parents[1] / "backend")]

from app.core.config import Settings
from app.services.agents import debate_agent as debate, discussion
from app.services.agents.inference import InferenceClient, InferenceServiceError, _extract_json_object
from app.services.agents.runtime_agents import list_static_agent_configs
from app.services.voting.voting import submit_round_vote
from runner.run_debate_prompt_replay import save


class ReplayTransport(httpx.AsyncClient):
    def __init__(self, budget, phase="voting", **kwargs):
        super().__init__(**kwargs)
        self.budget = budget
        self.requests = []
        self.phase = phase

    async def post(self, url, **kwargs):
        if self.budget[0] <= 0:
            raise InferenceServiceError("Vote replay request budget exhausted")
        self.budget[0] -= 1
        request = kwargs["json"]
        prompt = request["messages"][-1]["content"]
        context, _ = json.JSONDecoder().raw_decode(prompt.split("GAME_CONTEXT:\n", 1)[1])
        row = {"voter": context["your_id"], "phase": self.phase}
        self.requests.append(row)
        start = perf_counter()
        try:
            response = await super().post(url, **kwargs)
            row["http_status"] = response.status_code
            if response.is_success:
                payload = response.json()
                row.update(provider=payload.get("provider"), model=payload.get("model"),
                           cost=(payload.get("usage") or {}).get("cost"))
                content = payload["choices"][0]["message"].get("content")
                if content:
                    try:
                        data = json.loads(_extract_json_object(content))
                        row["ballot"] = {key: data[key] for key in ("target_id", "probabilities") if key in data}
                    except ValueError:
                        pass
            return response
        except httpx.RequestError as exc:
            row["transport_error"] = type(exc).__name__
            raise
        finally:
            row["seconds"] = perf_counter() - start


def state_for(record):
    names = {player["id"]: player["name"] for player in record["players"]}
    return SimpleNamespace(
        id=record["id"], secret_word=record["word"], topic=record["topic"], imposter_player_id=record["imposter"],
        player_names_by_id=names, playing_order=list(names),
        turns=[SimpleNamespace(responses=[SimpleNamespace(agent_id=clue["player_id"], agent_response=clue["text"])
                                        for clue in record["clues"]])],
        status="discussion",
        discussion=SimpleNamespace(messages=[SimpleNamespace(**row) for row in record["messages"]],
                                   deadline=datetime.max.replace(tzinfo=UTC), _vote_ballots={}),
    )


async def run_arm(record, settings, probability_vote, budget, *, debate_turns=False, cache_ballots=False):
    state = state_for(record)
    agents = [replace(agent, id=player_id, name=state.player_names_by_id[player_id])
              for agent, player_id in zip(list_static_agent_configs(), record["agents"], strict=True)]
    settings = settings.model_copy(update={"vote_probabilities_enabled": probability_vote})
    entry = {}
    if debate_turns:
        turn_settings = settings.model_copy(update={"vote_probabilities_enabled": cache_ballots})
        async with ReplayTransport(budget, phase="discussion", timeout=35) as http:
            client = InferenceClient(turn_settings, http_client=http)

            async def replay_turn(agent):
                runtime = discussion.AgentRuntime(generation_id=agent.id)
                runtime.memory.processed_through = max(0, len(state.discussion.messages) - debate.UNSEEN_BATCH)
                snapshot = debate.capture_snapshot(state, agent.id, agent.id, runtime.memory)
                try:
                    result = await debate.run_turn(snapshot, agent, client)
                except InferenceServiceError:
                    return None
                decision = result["decision"]
                emitted_comment = bool(decision.own_clue_comment or decision.replies)
                # Both arms vote on the same recorded transcript. Commit only private state.
                result["decision"] = decision.model_copy(update={"own_clue_comment": None, "replies": []})
                discussion.commit_turn(state, runtime, snapshot, result)
                return emitted_comment

            turn_started = perf_counter()
            turns = await asyncio.gather(*(replay_turn(agent) for agent in agents))
            entry.update(debate_completed=sum(turn is not None for turn in turns),
                         debate_comments=sum(turn is True for turn in turns), debate_attempted=len(turns),
                         debate_seconds=perf_counter() - turn_started,
                         debate_requests=http.requests, cached_before_vote=len(state.discussion._vote_ballots))
    started = perf_counter()
    async with ReplayTransport(budget, timeout=35) as http:
        entry["requests"] = http.requests
        try:
            result = await submit_round_vote(state, agents, None, settings, http_client=http)
        except InferenceServiceError as exc:
            entry["error"] = str(exc)
        else:
            entry["targets"] = {vote.voter_agent_id: vote.voted_for for vote in result.agent_votes}
            entry["group_target"] = result.group_voted_player_id
        entry["seconds"] = perf_counter() - started
        return entry


def summarize(rounds, results, arms=("target", "probability")):
    paired = [record for record in rounds if all(
        "targets" in results.get(record["id"], {}).get(arm, {}) for arm in arms)]
    metrics = {"paired_rounds": len(paired), "planned_rounds": len(rounds), "arms": {}}
    for arm in arms:
        valid = [results[record["id"]][arm] for record in paired]
        regular_votes = [(target, record["imposter"]) for record, trial in zip(paired, valid, strict=True)
                         for voter, target in trial["targets"].items() if voter != record["imposter"]]
        timings = sorted(trial["seconds"] for trial in valid)
        attempted = [pair[arm] for pair in results.values() if arm in pair]
        measured = valid if arm in ("fresh", "cached") else attempted
        calls = [row for trial in measured for row in trial["requests"]]
        retried = sum(max(0, count - 1) for trial in measured
                      for count in Counter(row["voter"] for row in trial["requests"]
                                           if row.get("http_status") == 200).values())
        metrics["arms"][arm] = dict(
            regular_correct=sum(target == imposter for target, imposter in regular_votes),
            regular_votes=len(regular_votes),
            imposters_caught=sum(trial["group_target"] == record["imposter"]
                                 for record, trial in zip(paired, valid, strict=True)),
            ties=sum(trial["group_target"] is None for trial in valid),
            vote_seconds_median=median(timings) if timings else None,
            vote_seconds_p95=timings[ceil(len(timings) * 0.95) - 1] if timings else None,
            requests=len(calls), successful_response_retries=retried,
            providers=dict(Counter(row["provider"] for row in calls if row.get("provider"))),
            cost=sum(row.get("cost") or 0 for row in calls),
        )
        if arm in ("fresh", "cached"):
            debate_calls = [row for trial in valid for row in trial["debate_requests"]]
            debate_response_retries = sum(
                max(0, count - 1) for trial in valid for count in Counter(
                    row["voter"] for row in trial["debate_requests"] if row.get("http_status") == 200
                ).values()
            )
            metrics["arms"][arm].update(
                completed_rounds=sum("targets" in trial for trial in attempted),
                all_vote_requests=sum(len(trial["requests"]) for trial in attempted),
                debate_attempted=sum(trial["debate_attempted"] for trial in valid),
                debate_completed=sum(trial["debate_completed"] for trial in valid),
                debate_comment_turns=sum(trial["debate_comments"] for trial in valid),
                debate_response_retries=debate_response_retries,
                cached_ballots=sum(trial["cached_before_vote"] for trial in valid),
                agents_called_at_vote=sum(len({row["voter"] for row in trial["requests"]}) for trial in valid),
                debate_seconds_median=median([trial["debate_seconds"] for trial in valid]) if valid else None,
                debate_cost=sum(row.get("cost") or 0 for row in debate_calls),
            )
    return metrics


async def collect(source, output, *, compare_cached=False):
    output.mkdir(parents=True, exist_ok=True)
    rounds = json.loads(source.read_text(encoding="utf-8"))
    settings = Settings(inference_mode="remote", openrouter_strict_gameplay_schema_enabled=True)
    if settings.llm_config.provider != "openrouter":
        raise ValueError("This comparison requires the configured OpenRouter model")
    if not settings.get_env_value(settings.llm_config.api_key_env or "OPENROUTER_API_KEY"):
        raise ValueError("The OpenRouter API key is missing")
    checkpoint = output / "checkpoint.json"
    model = settings.llm_config.model
    arms = ("fresh", "cached") if compare_cached else ("target", "probability")
    ledger = (json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists()
              else {"model": model, "source": str(source.resolve()), "rounds": {}, "compare_cached": compare_cached})
    if ledger["model"] != model or ledger["source"] != str(source.resolve()) or ledger.get("compare_cached", False) != compare_cached:
        raise ValueError("Use a fresh output directory for a different model or source")
    results = ledger["rounds"]
    budget = [max(0, 60 - sum(len(trial["requests"]) + len(trial.get("debate_requests", ()))
                              for pair in results.values() for trial in pair.values()))]
    rng = random.Random(20261207)

    async def compare(record, order):
        pair = results.setdefault(record["id"], {})
        for arm in order:
            if arm not in pair:
                pair[arm] = await run_arm(record, settings, arm != "target", budget,
                                          debate_turns=compare_cached, cache_ballots=arm == "cached")
                save(checkpoint, ledger)
                print(f"{record['id']} {arm}: {'complete' if 'targets' in pair[arm] else 'failed'}", flush=True)

    await asyncio.gather(*(compare(record, rng.sample(arms, 2)) for record in rounds))
    metrics = {"model": model, **summarize(rounds, results, arms)}
    save(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)
    return len(rounds) == metrics["paired_rounds"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-cached", action="store_true", help="Compare generating ballots during debate and voting.")
    args = parser.parse_args()
    raise SystemExit(0 if asyncio.run(collect(args.source, args.output, compare_cached=args.compare_cached)) else 1)
