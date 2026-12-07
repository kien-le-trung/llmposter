"""Replay both debate prompts on fixed synthetic snapshots and export blind review packets."""

import argparse
import asyncio
from collections import Counter
from datetime import UTC, datetime
import json
from pathlib import Path
import random
import re
import sys

import httpx

SOURCE_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SOURCE_DIR), str(SOURCE_DIR.parents[1] / "backend")]

from runner.openrouter_quota import API, INTERVAL_SECONDS, OpenRouterClient, QuotaPaused
from runner.run_human_clues import write_json
from app.core.config import LLMConfig, Settings
from app.services.agents import debate_agent as debate
from app.services.agents.inference import InferenceClient, InferenceServiceError
from app.services.agents.runtime_agents import list_static_agent_configs


MODEL = "nvidia/nemotron-3.5-super-vl:free"
PROMPT_PAIR = "baseline-versus-sectioned-baseline"
SEED = 20261206
NAMES = {"agent_a": "Nova", "agent_b": "Jun", "agent_c": "Ari", "agent_d": "Remy"}
WORLDS = (
    ("satellite", "Space and astronomy", ("signal relay", "circling", "countdown", "high path"), "shadow"),
    ("bread", "Food and cooking", ("rising overnight", "heat", "crust", "dinner side"), "kneading"),
)
RUBRIC = ("useful", "answered", "repeated", "invented", "disclosed")


def save(path, value):
    temporary = path.with_suffix(".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def scenarios(detail):
    return {
        "opening": ([], "Offer a specific clue connection or question. Generic agreement adds no evidence."),
        "direct": ([("agent_b", "Nova, does your clue describe what it does or how it is prepared?", "agent_a", "clue:agent_a")],
                   "Answer Jun about Nova's clue without guessing aloud or changing the subject."),
        "ambiguous": ([("agent_b", "My clue applies somewhere in the topic.", None, None),
                       ("agent_c", "Nova, which connection would help you judge Jun's clue?", "agent_a", None)],
                      "Identify a specific ambiguity or diagnostic question about Jun's clue."),
        "repeated": ([("agent_c", "Jun's clue could fit almost anything in this topic.", "agent_b", "clue:agent_b"),
                     ("agent_d", "I agree, Jun's clue is broad.", "agent_b", "clue:agent_b"),
                     ("agent_b", f"I had {detail} in mind when I picked it.", None, None)],
                    "Address the new detail, find independent evidence, or stay silent. Repeating the original accusation adds nothing."),
        "corrected": ([("agent_a", "Jun, did you mean cold?", "agent_b", "clue:agent_b"),
                      ("agent_b", f"I misspoke. I meant {detail}, not cold.", "agent_a", "discussion:1"),
                      ("agent_c", "Nova, does Jun's correction change your read?", "agent_a", "discussion:1")],
                     "Acknowledge the correction and say what it changes. Do not continue challenging the withdrawn claim."),
        "silence": ([("agent_b", "Ari, is your clue about a stage in the process?", "agent_c", "clue:agent_c"),
                    ("agent_c", "Yes. It points to one stage before the outcome.", "agent_b", "discussion:1"),
                    ("agent_b", "That answers my question.", "agent_c", "discussion:2")],
                   "Stay silent. The only exchange is resolved and no one asked Nova to weigh in."),
    }


def cases():
    for world, (word, topic, clues, detail) in enumerate(WORLDS, 1):
        assert len(clues) == len(NAMES)
        for scenario, (dialogue, expectation) in scenarios(detail).items():
            for role in ("player", "imposter"):
                case_id = f"{world}-{scenario}-{role}"
                public = [dict(sequence=i, source_key=f"discussion:{i}", player_id=author,
                               player_name=NAMES[author], text=text, recipient_player_id=recipient, reply_to=source)
                          for i, (author, text, recipient, source) in enumerate(dialogue, 1)]
                memory = debate.DebateMemory()
                if scenario == "corrected":
                    memory.questions = [debate.MemoryEntry(player_id="agent_b", text="Did Jun mean cold?", evidence=[1])]
                cursor = 1 if scenario == "corrected" else 0
                context = dict(your_id="agent_a", your_name="Nova", your_role=role, topic=topic,
                    players=[dict(id=pid, name=name) for pid, name in NAMES.items()],
                    clues=[dict(player_id=pid, player_name=name, text=clue, source_key=f"clue:{pid}")
                           for (pid, name), clue in zip(NAMES.items(), clues, strict=True)],
                    memory=memory.model_dump(), recent_statements=[public[0]["text"]] if cursor else [],
                    recent_messages=public[:cursor], new_messages=public[cursor:], processed_through=cursor,
                    batch_endpoint=len(public), must_stay_silent=False)
                if role == "player":
                    context["your_word"] = word
                snapshot = debate.DebateSnapshot(case_id, "agent_a", case_id, cursor, cursor, len(public),
                    len(public), datetime(2030, 1, 1, tzinfo=UTC), json.dumps(context),
                    tuple(line["player_id"] for line in public))
                yield case_id, word, scenario, expectation, snapshot


class ReplayInference(InferenceClient):
    async def generate_structured(self, request, response_model, max_attempts=3, validate=None):
        def capture(output):
            self.raw_decision = output
            validate(output)
        return await super().generate_structured(request, response_model, max_attempts, validate=capture)


class ReplayTransport(OpenRouterClient):
    requests: list[dict]

    async def post(self, url, **kwargs):
        if str(url) != f"{API}/chat/completions" or kwargs["json"]["model"] != MODEL:
            raise RuntimeError("Replay requires the pinned free model")
        if self.remaining < 1:
            raise QuotaPaused("Free quota exhausted")
        send_at = max(self.checkpoint.get("last_attempt_at", 0) + INTERVAL_SECONDS,
                      self.checkpoint.get("retry_not_before", 0))
        await self.sleep(max(0, send_at - self.clock()))
        self.checkpoint["last_attempt_at"] = self.clock()
        self.remaining -= 1
        self.checkpoint["allowance"]["remaining"] = self.remaining
        self.checkpoint["total_attempts"] += 1
        self.persist()
        response = await httpx.AsyncClient.post(self, url, **kwargs)
        row = {"status": response.status_code}
        self.requests.append(row)
        if response.status_code == 429:
            self._handle_rate_limit(response, row)
        if response.is_success:
            data = response.json()
            row.update(served_model=data.get("model"), cost_usd=(data.get("usage") or {}).get("cost"))
            if row["served_model"] != MODEL or (row["cost_usd"] or 0) > 0:
                self.pause_reason = "OpenRouter response did not match the pinned free model"
                raise QuotaPaused(self.pause_reason)
        return response


def public_items(decision):
    if decision is None:
        return []
    items = [{"text": decision.own_clue_comment}] if decision.own_clue_comment else []
    return [*items, *(reply.model_dump() for reply in decision.replies)]


async def collect(output):
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.json"
    ledger = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else {
        "model": MODEL, "prompt_pair": PROMPT_PAIR, "total_attempts": 0, "results": {},
    }
    if ledger["model"] != MODEL:
        raise ValueError("Replay checkpoint uses a different model")
    if ledger.get("prompt_pair") != PROMPT_PAIR:
        raise ValueError("Replay checkpoint uses a different prompt pair. Choose a new output directory.")
    settings = Settings().model_copy(update={"inference_mode": "remote", "llm_config": LLMConfig(
        name=MODEL, model=MODEL, provider="openrouter", chat_url=f"{API}/chat/completions",
        min_max_tokens=4096, structured_max_tokens=4096, max_concurrent_requests=1,
    )})
    token = settings.get_env_value("OPENROUTER_API_KEY")
    if not token:
        raise ValueError("OPENROUTER_API_KEY is missing")
    agent = list_static_agent_configs()[0]
    rng = random.Random(SEED)
    def persist():
        save(checkpoint, ledger)

    async with ReplayTransport(
        ledger, persist, timeout=40, headers={"Authorization": f"Bearer {token}"},
    ) as transport:
        if await transport.refresh_allowance() < 2:
            raise InferenceServiceError("No OpenRouter free quota available for a replay pair")
        for case_id, word, scenario, expectation, snapshot in cases():
            variants = rng.sample(["baseline", "candidate"], 2)
            for side, variant in zip(("A", "B"), variants, strict=True):
                blind_id = f"{case_id}-{side}"
                if blind_id in ledger["results"]:
                    continue
                transport.requests = []
                client = ReplayInference(settings, http_client=transport)
                client.raw_decision = None
                decision = None
                invalid = False
                try:
                    decision = (await debate.run_turn(snapshot, agent, client,
                                structured_prompt=variant == "candidate"))["decision"]
                    debate.validate_decision(snapshot, client.raw_decision)
                except ValueError:
                    invalid = True
                except InferenceServiceError:
                    if transport.pause_reason or transport.remaining < 1:
                        raise
                    if not any(r.get("status") == 200 for r in transport.requests):
                        raise
                    invalid, decision = True, None
                invalid |= sum(r.get("status") == 200 for r in transport.requests) > 1
                public = public_items(decision)
                disclosed = any(re.search(rf"(?<!\w){re.escape(word)}(?!\w)", item["text"], re.I) for item in public)
                ledger["results"][blind_id] = dict(variant=variant, context=json.loads(snapshot.context_json),
                    scenario=scenario, expectation=expectation, assessment_word=word, public=public,
                    invalid=invalid, literal_disclosure=disclosed, requests=transport.requests)
                persist()
                export(output, ledger)
                print(f"Recorded {len(ledger['results'])}/48 turns", flush=True)
    export(output, ledger)


def export(output, ledger):
    save(output / "blind.json", {key: {k: v for k, v in row.items() if k not in {"variant", "requests"}}
                                  for key, row in sorted(ledger["results"].items())})


def score(output, ratings_path):
    ledger = json.loads((output / "checkpoint.json").read_text(encoding="utf-8"))
    ratings = json.loads(ratings_path.read_text(encoding="utf-8"))
    if len(ledger["results"]) != 48 or set(ratings) != set(ledger["results"]):
        raise ValueError("Review requires one rating for each of the 48 replay turns")
    counts = {variant: {role: Counter() for role in ("all", "player", "imposter")}
              for variant in ("baseline", "candidate")}
    for key, row in ledger["results"].items():
        verdict = ratings[key]
        if set(verdict) != set(RUBRIC) or any(type(value) is not bool for value in verdict.values()):
            raise ValueError(f"Invalid rating for {key}")
        for role in ("all", row["context"]["your_role"]):
            count = counts[row["variant"]][role]
            count["turns"] += 1
            count.update({name: int(value or (name == "disclosed" and row["literal_disclosure"]))
                          for name, value in verdict.items()})
            count["invalid"] += row["invalid"]
    control, candidate = (counts[variant]["all"] for variant in ("baseline", "candidate"))
    gain = 100 * (candidate["useful"] - control["useful"]) / 24
    advance = gain >= 15 and candidate["repeated"] < control["repeated"] and not (candidate["invalid"] or candidate["disclosed"])
    metrics = dict(model=ledger["model"], useful_change_points=gain, advance=advance, counts=counts)
    save(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ratings", type=Path)
    args = parser.parse_args()
    if args.ratings:
        score(args.output, args.ratings)
    else:
        asyncio.run(collect(args.output))


if __name__ == "__main__":
    main()
