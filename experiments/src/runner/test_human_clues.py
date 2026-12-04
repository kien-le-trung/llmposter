import argparse
import asyncio
import csv
import json

from runner.prepare_human_clues import load_human_examples
from runner.run_human_clues import CONDITIONS, HUMAN_MARKER, Process, run


def test_selects_unambiguous_successful_single_target_examples(tmp_path):
    rationale_path = tmp_path / "rationales.csv"
    guess_path = tmp_path / "guesses.csv"
    records = [
        (["trumpet"], "brass", "trumpet", "It is a brass instrument.", True),
        (["guitar"], "strings", "guitar", "It has strings.", False),
        (["car", "boat"], "transport", "car", "It carries people.", True),
        (["saxophone"], "jazz", "saxophone", "It often plays jazz.", True),
        (["bell"], "ring", "bell", "You ring it.", True),
        (["bell", "phone"], "ring", "bell", "You ring it.", True),
    ]
    with (
        rationale_path.open("w", newline="", encoding="utf-8") as rationales,
        guess_path.open("w", newline="", encoding="utf-8") as guesses,
    ):
        rationale_writer = csv.writer(rationales)
        guess_writer = csv.writer(guesses)
        for writer in (rationale_writer, guess_writer):
            writer.writerow(["base_text", "output"])
        for targets, clue, target, rationale, guessed in records:
            rationale_writer.writerow([f"targets: {targets}, clue: {clue}, target: {target}", rationale])
            guess_writer.writerow([
                f"remaining: [], rationale: {rationale}, target: {target}, hint: {clue}", guessed,
            ])

    assert load_human_examples(rationale_path, guess_path, {"saxophone"}) == [{
        "target": "trumpet", "clue": "brass", "rationale": "It is a brass instrument.",
    }]


def test_runs_both_arms_through_vllm_compatible_stub(tmp_path):
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([{"secret_word": "saxophone", "imposter_hint": "instrument"}]))
    examples = tmp_path / "examples.json"
    examples.write_text(json.dumps({"examples_by_word": {"saxophone": [
        {"target": "trumpet", "clue": "fanfare", "rationale": "It announces an entrance."},
        {"target": "piano", "clue": "keys", "rationale": "You press keys to play it."},
    ]}}))
    output = tmp_path / "results"

    async def exercise():
        stub = Process("latency_benchmark.stub:create_app", {
            "LATENCY_STUB_DELAY": "0.01",
        }, tmp_path / "stub.log")
        try:
            stub.start()
            await stub.wait_until_healthy()
            await run(argparse.Namespace(
                cases=cases, examples=examples, vllm_url=stub.backend_url, model=None,
                api_key_env=None, output=output, discussion_seconds=1, repetitions=1,
                smoke_only=False,
            ))
        finally:
            stub.stop()

    asyncio.run(exercise())
    metrics = json.loads((output / "metrics.json").read_text())
    for condition in CONDITIONS:
        assert metrics[condition]["completed"] == 1
        assert metrics[condition]["guesses_scored"] == 1
        regular = (output / condition / "non_imposter_smoke_prompt.txt").read_text()
        imposter = (output / condition / "imposter_smoke_prompt.txt").read_text()
        assert HUMAN_MARKER not in imposter and "saxophone" not in imposter
        assert (HUMAN_MARKER in regular) == (condition == "human_examples")
        assert ("It announces an entrance." in regular) == (condition == "human_examples")
    games = [json.loads(line) for line in (output / "games.jsonl").read_text().splitlines()]
    assert len(games) == 2 and all(
        row["status"] == "complete" and row["imposter_id"] and row["vote"] for row in games
    )
    assert len((output / "blind_ratings.csv").read_text().splitlines()) > 1
