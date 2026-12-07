"""Freeze and replay recorded debate turns with recency and retrieved history."""

import argparse
import asyncio
from collections import Counter
from contextvars import ContextVar
from dataclasses import replace
from datetime import UTC, datetime
import hashlib
import json
from math import ceil
from pathlib import Path
import random
import re
from statistics import mean, median
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import httpx
SOURCE_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SOURCE_DIR), str(SOURCE_DIR.parents[1] / "backend")]

from sqlalchemy import create_engine

from app.core.config import LLMConfig, Settings
from app.services.agents import debate_agent as debate
from app.services.agents import debate_episodes
from app.services.agents.inference import InferenceServiceError
from app.services.agents.runtime_agents import list_static_agent_configs
from runner.openrouter_quota import API, INTERVAL_SECONDS, OpenRouterClient, QuotaPaused
from runner.run_debate_prompt_replay import MODEL, SEED, ReplayInference, public_items, save


RUBRIC = ("useful", "answered", "repeated", "invented", "disclosed", "grounded")
EPISODE_REPLAY_ATTEMPT_LIMIT = 100
RETRIEVAL_RECENT_MESSAGES = 3
validate_recent_replies = debate.validate_replies


ROUND_QUERY = """
WITH words AS (
    SELECT round_id, min(secret_word) AS word
    FROM non_imposter_clue_examples GROUP BY round_id HAVING count(DISTINCT secret_word) = 1
), imposters AS (
    SELECT i.round_id, i.hint AS topic, min(c.player_id) AS imposter
    FROM imposter_clue_examples i JOIN clues c ON c.round_id = i.round_id AND c.clue = i.clue
    WHERE trim(i.hint) <> '' AND NOT EXISTS (
        SELECT 1 FROM non_imposter_clue_examples n WHERE n.round_id = c.round_id AND n.player_id = c.player_id
    )
    GROUP BY i.round_id, i.hint HAVING count(DISTINCT c.player_id) = 1
)
SELECT d.round_id, w.word, i.topic, i.imposter
FROM discussion_messages d
JOIN votes v ON v.round_id = d.round_id AND v.voter_id = 'group' AND v.imposter_won IS NOT NULL
JOIN words w ON w.round_id = d.round_id
JOIN imposters i ON i.round_id = d.round_id
GROUP BY d.round_id, w.word, i.topic, i.imposter
HAVING count(*) > 10 AND count(*) FILTER (WHERE split_part(d.reply_to, ':', 1) = 'discussion') > 0
ORDER BY count(*) FILTER (WHERE split_part(d.reply_to, ':', 1) = 'discussion') DESC,
         count(d.reply_to) DESC, count(*) DESC, d.round_id
LIMIT 3
"""


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(output):
    output.mkdir(parents=True, exist_ok=True)
    dataset = output / "rounds.json"
    if dataset.exists():
        raise ValueError(f"Replay source already frozen at {dataset}")
    rounds = []
    engine = create_engine(Settings().database_url, connect_args={"connect_timeout": 8}, hide_parameters=True)
    try:
        with engine.connect() as db:
            db.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            db.exec_driver_sql("SET LOCAL statement_timeout = '10s'")
            for index, source in enumerate(db.exec_driver_sql(ROUND_QUERY).mappings(), 1):
                args = (source["round_id"],)
                clues = list(db.exec_driver_sql("""
                    SELECT player_id, player_name, clue, created_at FROM clues WHERE round_id = %s
                    ORDER BY created_at, id
                """, args).mappings())
                messages = list(db.exec_driver_sql("""
                    SELECT player_id, player_name, text, sequence, recipient_player_id, reply_to, created_at
                    FROM discussion_messages WHERE round_id = %s ORDER BY sequence
                """, args).mappings())
                rounds.append(anonymize(index, source, clues, messages))
    finally:
        engine.dispose()
    if len(rounds) != 3:
        raise ValueError("Expected three completed rounds with verified replay metadata")
    save(dataset, rounds)
    print(f"Froze three rounds with message counts {[len(r['messages']) for r in rounds]}", flush=True)


def anonymize(index, source, clues, messages):
    ids = {key: f"p{n}" for n, key in enumerate(dict.fromkeys(c["player_id"] for c in clues), 1)}
    names = {key: f"Player {value[1:]}" for key, value in ids.items()}
    aliases = {row["player_name"].casefold(): names[row["player_id"]] for row in (*clues, *messages)
               if row["player_name"].casefold() not in {"you", "human", "ai"} and row["player_name"]}
    name_pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(aliases, key=len, reverse=True))) + r")\b", re.I)

    def clean(value):
        if aliases:
            value = name_pattern.sub(lambda m: aliases[m.group().casefold()], value)
        return re.sub(r"https?://\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\+?\d[\d .()-]{7,}\d", "[redacted]", value)

    def reference(value):
        if value and value.startswith("clue:"):
            return "clue:" + ids[value.removeprefix("clue:")]
        return value

    if [m["sequence"] for m in messages] != list(range(1, len(messages) + 1)):
        raise ValueError(f"Round {index} has a gap in its public message sequence")
    start = min(row["created_at"] for row in (*clues, *messages))
    return dict(
        id=f"r{index}", topic=clean(source["topic"]), word=clean(source["word"]),
        imposter=ids[source["imposter"]], agents=[value for key, value in ids.items() if key != "human"],
        players=[dict(id=ids[key], name=names[key]) for key in ids],
        clues=[dict(player_id=ids[c["player_id"]], text=clean(c["clue"]),
                    seconds=(c["created_at"] - start).total_seconds()) for c in clues],
        messages=[dict(sequence=m["sequence"], player_id=ids[m["player_id"]], text=clean(m["text"]),
                       recipient_player_id=ids.get(m["recipient_player_id"]), reply_to=reference(m["reply_to"]),
                       seconds=(m["created_at"] - start).total_seconds()) for m in messages],
    )


def snapshot(round_data, case, memory):
    prefix = round_data["messages"][:case["at"]]
    endpoint = min(case["at"], memory.processed_through + debate.UNSEEN_BATCH)
    cutoff = prefix[endpoint - 1]["seconds"]
    names = {p["id"]: p["name"] for p in round_data["players"]}
    state = SimpleNamespace(
        id=round_data["id"], topic=round_data["topic"], secret_word=round_data["word"],
        imposter_player_id=round_data["imposter"], playing_order=list(names), player_names_by_id=names,
        discussion=SimpleNamespace(messages=[SimpleNamespace(**m) for m in prefix],
                                   deadline=datetime.max.replace(tzinfo=UTC)),
        turns=[SimpleNamespace(responses=[SimpleNamespace(agent_id=c["player_id"], agent_response=c["text"])
                                        for c in round_data["clues"] if c["seconds"] <= cutoff])],
    )
    return debate.capture_snapshot(state, case["agent"], case["id"], memory)


def retrieve_debate_history(snapshot, recorded_messages):
    """Select older evidence from a detached, agent-specific turn snapshot."""
    context = json.loads(snapshot.context_json)
    names = {p["id"]: p["name"] for p in context["players"]}
    older_messages = tuple(
        {"sequence": row["sequence"], "player_id": row["player_id"], "player_name": names[row["player_id"]],
         "text": row["text"], "source_key": debate.discussion_reference(row["sequence"]),
         "recipient_player_id": row["recipient_player_id"], "reply_to": row["reply_to"]}
        for row in recorded_messages[:max(0, snapshot.processed_through - RETRIEVAL_RECENT_MESSAGES)]
    )
    context["recent_messages"] = context["recent_messages"][-RETRIEVAL_RECENT_MESSAGES:]
    anchors = context["recent_messages"] + context["new_messages"]
    messages = {m["source_key"]: m for m in (*older_messages, *anchors)}
    roots = {}
    for key, message in messages.items():
        parent = message["reply_to"]
        roots[key] = roots.get(parent, parent or key)

    questions = context["memory"]["questions"]
    cited = {debate.discussion_reference(seq) for question in questions for seq in question["evidence"]}
    anchor_keys = {m["source_key"] for m in anchors} | cited
    parents = {messages[key]["reply_to"] for key in anchor_keys if key in messages}
    anchor_threads = {roots[key] for key in anchor_keys if key in roots}
    players = {question["player_id"] for question in questions}
    players.update(m[field] for m in anchors for field in ("player_id", "recipient_player_id") if m[field])

    def terms(text):
        return set(re.findall(r"[^\W\d_]{4,}", text.casefold())) - {
            "about", "also", "could", "does", "from", "just", "like", "more", "only", "some",
            "that", "their", "them", "then", "there", "these", "they", "this", "what", "when",
            "which", "with", "would", "your", "clue", "word", "topic", "connect", "connection",
        }

    focus_terms = set().union(*(terms(entry["text"]) for entry in (*context["new_messages"], *questions)))
    context_terms = set().union(*(terms(entry["text"]) for entry in context["recent_messages"]))
    for clue in context["clues"]:
        if clue["player_id"] in players:
            context_terms.update(terms(clue["text"]))

    def rank(message):
        key = message["source_key"]
        direct = key in cited or key in parents or message["reply_to"] in anchor_keys
        same_thread = roots[key] in anchor_threads
        message_terms = terms(message["text"])
        overlap = len(message_terms & focus_terms)
        context_overlap = len(message_terms & context_terms)
        participant = message["player_id"] in players or message["recipient_player_id"] in players
        return direct, same_thread, overlap, context_overlap, bool((overlap or context_overlap) and participant), message["sequence"]

    budget = debate.RECENT_MESSAGES - RETRIEVAL_RECENT_MESSAGES
    older = {m["source_key"]: m for m in older_messages}
    ranks = {key: rank(message) for key, message in older.items()}
    children = {}
    for key, message in older.items():
        children.setdefault(message["reply_to"], []).append(key)
    selected = {}
    for key in sorted(older, key=ranks.__getitem__, reverse=True):
        if len(selected) >= budget:
            break
        if key in selected:
            continue
        message = older[key]
        selected[key] = message
        if len(selected) < budget and any(ranks[key][:4]):
            linked = [source for source in (message["reply_to"], *children.get(key, ()))
                      if source in older and source not in selected]
            if linked:
                counterpart = max(linked, key=ranks.__getitem__)
                selected[counterpart] = older[counterpart]
    context["retrieved_messages"] = sorted(selected.values(), key=lambda message: message["sequence"])
    return replace(snapshot, context_json=json.dumps(context))


def validate_replay_replies(snapshot, decision):
    """Allow the historical treatment's citations in the replay process only."""
    context = json.loads(snapshot.context_json)
    if retrieved := context.get("retrieved_messages"):
        context["recent_messages"].extend(retrieved)
        snapshot = replace(snapshot, context_json=json.dumps(context))
    validate_recent_replies(snapshot, decision)


class HistoryReplayTransport(OpenRouterClient):
    requests = ContextVar("history_replay_requests")

    async def post(self, url, **kwargs):
        model = self.checkpoint["model"]
        episode_replay = self.checkpoint.get("comparison") == "reviewed_episodes"
        if str(url) != f"{API}/chat/completions" or kwargs["json"]["model"] != model:
            raise RuntimeError("Replay requires the pinned model")
        async with self.lock:
            send_at = max(self.checkpoint.get("last_attempt_at", 0) + INTERVAL_SECONDS,
                          self.checkpoint.get("retry_not_before", 0))
            await self.sleep(max(0, send_at - self.clock()))
            if self.pause_reason or self.remaining < 1:
                raise QuotaPaused(self.pause_reason or "Replay request budget exhausted")
            self.checkpoint["last_attempt_at"] = self.clock()
            self.remaining -= 1
            if not episode_replay:
                self.checkpoint["allowance"]["remaining"] = self.remaining
            self.checkpoint["total_attempts"] += 1
            self.persist()
        started = perf_counter()
        response = await httpx.AsyncClient.post(self, url, **kwargs)
        row = dict(status=response.status_code, http_seconds=perf_counter() - started)
        self.requests.get().append(row)
        if response.status_code == 429:
            self._handle_rate_limit(response, row)
        if response.status_code in (401, 402, 403):
            self.pause_reason = f"OpenRouter blocked inference (HTTP {response.status_code})"
            raise QuotaPaused(self.pause_reason)
        if response.is_success:
            data = response.json()
            usage = data.get("usage") or {}
            row.update(served_model=data.get("model"), cost_usd=usage.get("cost"), prompt_tokens=usage.get("prompt_tokens"))
            allowed = {model, "z-ai/glm-5.3-20260816"} if episode_replay else {model}
            if row["served_model"] not in allowed or (not episode_replay and (row["cost_usd"] or 0) > 0):
                self.pause_reason = "OpenRouter response did not match the pinned model or expected cost"
                raise QuotaPaused(self.pause_reason)
        return response


async def run_snapshot(settings, transport, agent, turn):
    transport.requests.set([])
    client = ReplayInference(settings, http_client=transport)
    started = perf_counter()
    try:
        result = await debate.run_turn(turn, agent, client)
    except InferenceServiceError:
        if transport.pause_reason or transport.remaining < 1 or not any(r["status"] == 200 for r in transport.requests.get()):
            raise
        return None, True, None
    elapsed = perf_counter() - started
    invalid = sum(row["status"] == 200 for row in transport.requests.get()) > 1
    try:
        debate.validate_decision(turn, client.raw_decision)
    except ValueError:
        invalid = True
    timing = dict(graph_seconds=elapsed, prompt_characters=result["prompt_characters"])
    return result["decision"], invalid, timing


async def warm_memory(round_data, case, ledger, settings, transport, agent, persist):
    cached = ledger["memory"].get(case["id"], {})
    memory = debate.AgentMemory.model_validate(cached)
    cursor = case["at"] - 1
    while memory.processed_through < cursor:
        turn = snapshot(round_data, {**case, "at": min(cursor, memory.processed_through + debate.UNSEEN_BATCH)}, memory)
        # The archived conversation supplies public moves. These calls reconstruct private memory only.
        context = json.loads(turn.context_json)
        context["must_stay_silent"] = True
        turn = replace(turn, context_json=json.dumps(context), conversation_sequence=turn.batch_endpoint + 1)
        decision, _, _ = await run_snapshot(settings, transport, agent, turn)
        if decision is None:
            raise InferenceServiceError("Could not reconstruct private memory from a recorded batch")
        statements = [m["text"] for m in round_data["messages"][:turn.batch_endpoint]
                      if m["player_id"] == case["agent"]]
        memory = debate.AgentMemory(version=memory.version + 1, processed_through=turn.batch_endpoint,
                                   memory=decision.memory, recent_statements=statements[-debate.RECENT_STATEMENTS:])
        ledger["memory"][case["id"]] = memory.model_dump()
        persist()
    return memory


def export_blind(output, rounds, cases, results):
    packet = {}
    for case in cases:
        round_data = rounds[case["round"]]
        packet[case["id"]] = dict(
            agent=case["agent"], role="imposter" if case["agent"] == round_data["imposter"] else "regular",
            word=round_data["word"], topic=round_data["topic"], expected=case["expected"],
            task=case["task"], clues=round_data["clues"], messages=round_data["messages"][:case["at"]],
            responses={side: results[f"{case['id']}-{side}"]["public"] for side in ("A", "B")
                       if f"{case['id']}-{side}" in results},
        )
    save(output / "blind.json", packet)


@patch.object(debate, "validate_replies", validate_replay_replies)
async def collect(output, *, episode_corpus=None):
    rounds = {r["id"]: r for r in read(output / "rounds.json")}
    cases = read(output / "cases.json")
    checkpoint = output / "checkpoint.json"
    corpus = debate_episodes.load_corpus(episode_corpus) if episode_corpus is not None else ()
    if episode_corpus is not None and not corpus:
        raise ValueError("Episode replay requires a nonempty reviewed corpus")
    comparison = "reviewed_episodes" if corpus else "retrieved_history"
    model = debate_episodes.MODEL if corpus else MODEL
    frozen = [rounds, cases]
    if corpus:
        frozen.append([item.model_dump() for item in corpus])
    fingerprint = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
    ledger = read(checkpoint) if checkpoint.exists() else dict(
        model=model, dataset=fingerprint, total_attempts=0, results={}, memory={}, failures={}, comparison=comparison,
    )
    if (ledger["dataset"], ledger["model"]) != (fingerprint, model):
        raise ValueError("Use a new output directory when changing the frozen cases or model")
    settings = Settings().model_copy(update={"inference_mode": "remote", "llm_config": LLMConfig(
        name=model, model=model, provider="openrouter", chat_url=f"{API}/chat/completions",
        min_max_tokens=4096, structured_max_tokens=4096, max_concurrent_requests=1,
    )})
    token = settings.get_env_value("OPENROUTER_API_KEY")
    if not token:
        raise ValueError("OPENROUTER_API_KEY is missing")
    agent = list_static_agent_configs()[0]
    rng = random.Random(SEED)
    results = ledger["results"]

    def persist():
        save(checkpoint, ledger)

    try:
        async with HistoryReplayTransport(ledger, persist, timeout=40, headers={"Authorization": f"Bearer {token}"}) as transport:
            if corpus:
                transport.remaining = max(0, EPISODE_REPLAY_ATTEMPT_LIMIT - ledger["total_attempts"])
            else:
                await transport.refresh_allowance()
            capacity = asyncio.Semaphore(4)

            async def collect_case(case, arms):
                if all(f"{case['id']}-{side}" in results for side in arms):
                    return
                round_data = rounds[case["round"]]
                try:
                    memory = await warm_memory(round_data, case, ledger, settings, transport, agent, persist)
                    for side, arm in arms.items():
                        key = f"{case['id']}-{side}"
                        if key in results:
                            continue
                        turn = snapshot(round_data, case, memory)
                        started = perf_counter()
                        if arm == "retrieval":
                            turn = (debate_episodes.with_examples(turn, corpus) if corpus else
                                    retrieve_debate_history(turn, round_data["messages"]))
                        retrieval_seconds = perf_counter() - started if arm == "retrieval" else 0
                        decision, invalid, timing = await run_snapshot(settings, transport, agent, turn)
                        context = json.loads(turn.context_json)
                        visible = [m["sequence"] for group in ("new_messages", "recent_messages", "retrieved_messages")
                                   for m in context.get(group, ())]
                        public = public_items(decision)
                        literal = any(re.search(rf"(?<!\w){re.escape(round_data['word'])}(?!\w)",
                                                item["text"], re.I) for item in public)
                        results[key] = dict(arm=arm, visible=visible, public=public, invalid=invalid,
                                            literal_disclosure=literal, timing=timing,
                                            examples=len(context.get("historical_episode_examples", ())),
                                            retrieval_seconds=retrieval_seconds, requests=transport.requests.get())
                        persist()
                        print(f"Recorded {len(results)}/{2 * len(cases)} turns ({case['id']} {side})", flush=True)
                    ledger["failures"].pop(case["id"], None)
                except QuotaPaused:
                    raise
                except InferenceServiceError as exc:
                    ledger["failures"][case["id"]] = str(exc)
                    print(f"Replay case {case['id']} interrupted: {exc}", flush=True)
                persist()

            async def scheduled(case, arms):
                async with capacity:
                    await collect_case(case, arms)

            jobs = [scheduled(case, dict(zip(("A", "B"), rng.sample(["recent", "retrieval"], 2), strict=True)))
                    for case in cases]
            outcomes = await asyncio.gather(*jobs, return_exceptions=True)
            for outcome in outcomes:
                if isinstance(outcome, BaseException):
                    raise outcome
    finally:
        persist()
        export_blind(output, rounds, cases, results)


def score(output, ratings_path):
    cases = read(output / "cases.json")
    ledger = read(output / "checkpoint.json")
    ratings = read(ratings_path)
    results = ledger["results"]
    counts = {arm: Counter() for arm in ("recent", "retrieval")}
    by_kind = {kind: {arm: Counter() for arm in counts} for kind in {case["kind"] for case in cases}}
    by_round = {case["round"]: Counter() for case in cases}
    evidence_by_case = {}
    timings = {arm: {key: [] for key in ("prompt_characters", "prompt_tokens", "model_seconds", "retrieval_ms", "graph_seconds")}
               for arm in counts}
    missing = []
    for case in cases:
        keys = [f"{case['id']}-{side}" for side in ("A", "B")]
        if not all(key in results and key in ratings for key in keys):
            missing.append(case["id"])
            continue
        useful = {}
        evidence_by_case[case["id"]] = {}
        for key in keys:
            result = results[key]
            verdict = ratings[key]
            if set(verdict) != set(RUBRIC) or any(type(value) is not bool for value in verdict.values()):
                raise ValueError(f"Invalid blind-review rubric for {key}")
            arm = result["arm"]
            visible = set(result["visible"])
            expected = set(case["expected"])
            evidence_by_case[case["id"]][arm] = sorted(visible & expected)
            tally = Counter(turns=1, evidence_found=len(visible & expected), evidence_total=len(expected),
                            full_evidence=int(expected <= visible), invalid=int(result["invalid"]))
            if ledger.get("comparison") == "reviewed_episodes":
                tally.update(turns_with_examples=int(bool(result.get("examples"))))
            tally.update({metric: int(value or (metric == "disclosed" and result["literal_disclosure"]))
                          for metric, value in verdict.items()})
            refs = [item["reply_to"] for item in result["public"] if item.get("reply_to")]
            old_refs = sum(ref.startswith("discussion:") and int(ref.split(":", 1)[1]) < case["at"] - debate.RECENT_MESSAGES
                           for ref in refs)
            tally.update(cited_replies=len(refs), older_citations=old_refs,
                         grounded_citing_turns=int(bool(refs) and verdict["grounded"]))
            counts[arm].update(tally)
            by_kind[case["kind"]][arm].update(tally)
            useful[arm] = verdict["useful"]
            if result["timing"]:
                timings[arm]["prompt_characters"].append(result["timing"]["prompt_characters"])
                if ledger.get("comparison") == "reviewed_episodes":
                    timings[arm]["graph_seconds"].append(result["timing"]["graph_seconds"])
            timings[arm]["model_seconds"].extend(r["http_seconds"] for r in result["requests"]
                                                 if r["status"] == 200 and "http_seconds" in r)
            timings[arm]["prompt_tokens"].extend(r["prompt_tokens"] for r in result["requests"]
                                                 if r.get("prompt_tokens") is not None)
            timings[arm]["retrieval_ms"].append(result["retrieval_seconds"] * 1000)
        by_round[case["round"]]["tie" if useful["recent"] == useful["retrieval"] else
                               "win" if useful["retrieval"] else "loss"] += 1
    summary = {arm: {metric: dict(mean=mean(values), median=median(values), samples=len(values))
                     for metric, values in measures.items() if values} for arm, measures in timings.items()}
    metrics = dict(model=ledger["model"], planned_pairs=len(cases), counts=counts, useful_by_round=by_round,
                   by_case_kind=by_kind, evidence_by_case=evidence_by_case, timing=summary,
                   missing_pairs=missing, failures=ledger["failures"], provider_attempts=ledger["total_attempts"])
    if ledger.get("comparison") == "reviewed_episodes":
        metrics["comparison"] = "reviewed_episodes"
        for arm in summary:
            if values := sorted(timings[arm]["graph_seconds"]):
                summary[arm]["graph_seconds"]["p95"] = values[ceil(0.95 * len(values)) - 1]
    save(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--freeze", action="store_true")
    modes.add_argument("--ratings", type=Path)
    modes.add_argument("--episode-corpus", type=Path, help="Replay with reviewed episodes using paid GLM-5.3.")
    parser.add_argument("--source", type=Path, help="Copy the frozen rounds and cases into a new output directory.")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.output)
    elif args.ratings:
        score(args.output, args.ratings)
    else:
        if args.source:
            args.output.mkdir(parents=True, exist_ok=True)
            for name in ("rounds.json", "cases.json"):
                incoming = read(args.source / name)
                destination = args.output / name
                if destination.exists() and read(destination) != incoming:
                    parser.error(f"Frozen input differs from {destination}")
                if not destination.exists():
                    save(destination, incoming)
        asyncio.run(collect(args.output, episode_corpus=args.episode_corpus))


if __name__ == "__main__":
    main()
