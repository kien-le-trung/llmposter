"""Compare the current clue strategy with Cultural Codes on a reachable vLLM server."""

import argparse
import asyncio
from collections import Counter
from contextlib import asynccontextmanager
import csv
import json
import os
from pathlib import Path
import random
import re
import sys
from urllib.parse import urlsplit

import httpx

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parents[1]
for directory in (SRC, ROOT / "backend"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from backend_handler.api_client import BackendExperimentApiClient, BackendExperimentRequest  # noqa: E402
from evaluator.common import extract_clue_responses, resolve_imposter_player_id  # noqa: E402
from runner.dataset_loader import load_cases  # noqa: E402
from runner.run_latency import Process  # noqa: E402

CONDITIONS = ("current_strategy", "human_examples")
HUMAN_MARKER = "Human clue examples (historical data):"
DEFAULT_CASES = ROOT / "experiments/datasets/standard_benchmark_short.json"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_frozen_examples(path, cases):
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if not cases or len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Use a non-empty case file with unique case IDs.")
    held_out = {case.secret_word.casefold() for case in cases}
    examples_by_word = artifact["examples_by_word"]
    for word in held_out:
        examples = examples_by_word.get(word, [])
        if not 2 <= len(examples) <= 3:
            raise ValueError(f"Expected two or three frozen examples for {word!r}.")
        for field in ("target", "clue", "rationale"):
            if any(not isinstance(example.get(field), str) or not example[field].strip()
                   for example in examples):
                raise ValueError(f"Invalid {field} in frozen examples for {word!r}.")
        if any(example["target"].casefold().strip() in held_out for example in examples):
            raise ValueError("A frozen example contains a held-out target.")
    return artifact


def model_api(url):
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or parsed.hostname not in ("localhost", "127.0.0.1", "::1")
        or parsed.username or parsed.password or parsed.query or parsed.fragment
        or parsed.path.rstrip("/") not in ("", "/v1")
    ):
        raise ValueError("Use the existing tunnel's loopback URL, with an optional /v1 path.")
    return f"{parsed.scheme}://{parsed.netloc}/v1"


async def check_model(transport, api, requested):
    response = await transport.get(f"{api}/models")
    response.raise_for_status()
    model_ids = {row["id"] for row in response.json()["data"]}
    if requested and requested in model_ids:
        return requested
    if requested or len(model_ids) != 1:
        raise ValueError(f"Choose a served model with --model. Available: {sorted(model_ids)}")
    return model_ids.pop()


@asynccontextmanager
async def backend(output, condition, examples_by_word, llm_config, discussion_seconds):
    path = output / condition
    path.mkdir()
    database = (path / "game.sqlite3").as_posix()
    config_path = path / "config.json"
    write_json(config_path, {
        "database": database,
        "discussion_seconds": discussion_seconds,
        "llm_config": llm_config,
        "examples_by_word": examples_by_word if condition == "human_examples" else {},
        "prompt_dir": str(path),
    })
    process = Process("runner.human_clue_backend:create_app", {
        "DATABASE_URL": f"sqlite:///{database}",
        "HUMAN_CLUE_RUN_CONFIG": str(config_path),
    }, path / "backend.log")
    try:
        process.start()
        await process.wait_until_healthy()
        yield BackendExperimentApiClient(
            process.backend_url, timeout_seconds=300, request_timeout_seconds=150,
        )
    finally:
        process.stop()


async def play(client, case, repetition):
    return await client.run_request(BackendExperimentRequest(
        secret_word=case.secret_word, imposter_hint=case.imposter_hint,
        prompt_technique="few_shot", include_human=False, submit_vote=True,
        case_id=case.case_id, repetition_index=repetition,
    ))


def print_smoke_prompts(directory, condition, result):
    if not result.success or not result.vote_payload:
        raise RuntimeError(f"{condition} smoke game did not reach voting. See {directory / 'backend.log'}.")
    regular = (directory / "non_imposter_smoke_prompt.txt").read_text(encoding="utf-8")
    imposter = (directory / "imposter_smoke_prompt.txt").read_text(encoding="utf-8")
    if (HUMAN_MARKER in regular) != (condition == "human_examples") or HUMAN_MARKER in imposter:
        raise RuntimeError(f"{condition} smoke game used the wrong prompt.")
    print(f"\n--- {condition} outgoing smoke prompt ---\n{regular}", flush=True)


async def guess_secret(transport, api, model, hint, clues):
    prompt = (
        "Guess the secret word from the public hint and clues. "
        'Return only JSON with this shape: {"guess":"one best guess"}.\n'
        + json.dumps({"hint": hint, "clues": clues}, ensure_ascii=False)
    )
    try:
        response = await transport.post(f"{api}/chat/completions", json={
            "model": model, "temperature": 0, "max_tokens": 1024,
            "messages": [{"role": "user", "content": prompt}],
        })
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            return None
        start = content.find("{")
        if start >= 0:
            guess = json.JSONDecoder().raw_decode(content[start:])[0]["guess"]
            if isinstance(guess, str) and guess.strip():
                return guess.strip()
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
        pass
    return None


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def summary(rows, *, conditions=CONDITIONS, clue_length=(2, 5)):
    result = {}
    for condition in conditions:
        games = [row for row in rows if row["condition"] == condition]
        completed = [row for row in games if row["success"]]
        guesses = [row for row in completed if row["guess"] is not None]
        clues = [clue["agent_response"] for row in completed for clue in row["clues"]]
        duplicate_clues = 0
        for row in completed:
            counts = Counter(normalized(clue["agent_response"]) for clue in row["clues"])
            duplicate_clues += sum(count for text, count in counts.items() if text and count > 1)
        caught = sum(row["vote"]["imposter_won"] is False for row in completed)
        guessed = sum(normalized(row["guess"]) == normalized(row["word"]) for row in guesses)
        result[condition] = {
            "completed": len(completed),
            "failed": len(games) - len(completed),
            "imposter_caught": caught,
            "imposter_detection_rate": caught / len(completed) if completed else None,
            "guesses_scored": len(guesses),
            "guess_failures": len(completed) - len(guesses),
            "secret_guessed": guessed,
            "secret_guess_rate": guessed / len(guesses) if guesses else None,
            "clue_count": len(clues),
            "invalid_clues": sum(not clue_length[0] <= len(clue.split()) <= clue_length[1] for clue in clues),
            "missing_clues": sum(max(0, len(row["players"]) - len(row["clues"])) for row in games),
            "duplicate_clues": duplicate_clues,
        }
    return result


def rating_pairs(output, rows, *, conditions=CONDITIONS):
    groups = {}
    for row in rows:
        if row["success"] and row["imposter_id"]:
            groups.setdefault((row["case_id"], row["repetition"]), {})[row["condition"]] = row
    rng = random.Random(0)
    key = {}
    with (output / "blind_ratings.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pair_id", "secret_word", "clue_a", "clue_b",
                         "naturalness_a_b_tie", "a_recognizable_yes_no", "b_recognizable_yes_no"))
        for paired in groups.values():
            if len(paired) != 2:
                continue
            regulars = [
                [clue["agent_response"] for clue in paired[condition]["clues"]
                 if clue["agent_id"] != paired[condition]["imposter_id"]]
                for condition in conditions
            ]
            for left, right in zip(*regulars):
                pair_id = str(len(key) + 1)
                order = list(zip(conditions, (left, right)))
                rng.shuffle(order)
                key[pair_id] = {"a": order[0][0], "b": order[1][0]}
                writer.writerow((pair_id, paired[conditions[0]]["word"], order[0][1], order[1][1], "", "", ""))
    write_json(output / "rating_key.json", key)


async def run(args):
    cases = load_cases(args.cases)
    artifact = load_frozen_examples(args.examples, cases)
    api = model_api(args.vllm_url)
    token = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not token:
        raise ValueError(f"Set {args.api_key_env} in the process environment.")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with httpx.AsyncClient(timeout=60, headers=headers) as transport:
        model = await check_model(transport, api, args.model)
        llm_config = {
            "name": "HPC vLLM", "provider": "openai_compatible", "model": model,
            "chat_url": f"{api}/chat/completions", "api_key_env": args.api_key_env,
            "min_max_tokens": 128, "structured_max_tokens": 1024,
            "max_concurrent_requests": 4,
        }
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "params.json", {
            "conditions": CONDITIONS, "llm": llm_config,
            "repetitions": args.repetitions, "discussion_seconds": args.discussion_seconds,
            "cases": [vars(case) for case in cases], "frozen_examples": artifact,
        })
        rows = []
        async with (
            backend(output, CONDITIONS[0], {}, llm_config, args.discussion_seconds) as baseline,
            backend(output, CONDITIONS[1], artifact["examples_by_word"], llm_config,
                    args.discussion_seconds) as treatment,
        ):
            clients = dict(zip(CONDITIONS, (baseline, treatment), strict=True))
            for condition, client in clients.items():
                result = await play(client, cases[0], None)
                print_smoke_prompts(output / condition, condition, result)
            if args.smoke_only:
                return
            with (output / "games.jsonl").open("w", encoding="utf-8", buffering=1) as stream:
                for repetition in range(args.repetitions):
                    for index, case in enumerate(cases):
                        order = CONDITIONS if (repetition + index) % 2 == 0 else CONDITIONS[::-1]
                        for condition in order:
                            result = await play(clients[condition], case, repetition)
                            clues = extract_clue_responses(result)
                            guess = None
                            if result.success:
                                guess = await guess_secret(
                                    transport, api, model, case.imposter_hint,
                                    [clue["agent_response"] for clue in clues],
                                )
                            row = {
                                "condition": condition, "case_id": case.case_id, "word": case.secret_word,
                                "hint": case.imposter_hint, "repetition": repetition,
                                "round_id": result.round_id, "success": result.success,
                                "status": "complete" if result.success and result.vote_payload else result.status,
                                "error": result.error,
                                "latency_ms": result.latency_ms, "clues": clues, "guess": guess,
                                "players": (result.round_payload or {}).get("playing_order", []),
                                "discussion": (result.round_payload or {}).get("discussion", {}),
                                "imposter_id": resolve_imposter_player_id(result),
                                "vote": result.vote_payload,
                            }
                            rows.append(row)
                            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                            print(f"{condition} {case.case_id} #{repetition + 1}: {row['status']}", flush=True)
        write_json(output / "metrics.json", summary(rows))
        rating_pairs(output, rows)
        if any(not row["success"] for row in rows):
            raise SystemExit("Some games failed. See games.jsonl and the per-condition backend logs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-url", required=True)
    parser.add_argument("--model", help="Exact model ID advertised by vLLM. Auto-selected if unique.")
    parser.add_argument("--api-key-env")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory.")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--discussion-seconds", type=int, default=30)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.repetitions < 1 or not 1 <= args.discussion_seconds <= 600:
        parser.error("Repetitions must be positive and discussion must last 1 to 600 seconds.")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
