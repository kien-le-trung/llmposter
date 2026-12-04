"""Freeze Cultural Codes matches for the clue prompt experiment."""

import argparse
import ast
import asyncio
import csv
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
import re
import sys

import httpx

ROOT = Path(__file__).resolve().parents[3]
for directory in (ROOT / "backend", ROOT / "experiments/src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from app.core.config import Settings  # noqa: E402
from app.services.agents.inference import InferenceClient  # noqa: E402
from runner.dataset_loader import load_cases  # noqa: E402

DEFAULT_CASES = ROOT / "experiments/datasets/standard_benchmark_short.json"
RATIONALE_ROW = re.compile(r"targets: (\[.*?\]), clue: (.*), target: (.*)", re.DOTALL)


def normalized(text):
    return " ".join(text.casefold().split())


def load_human_examples(rationales_path, guesses_path, held_out):
    target_counts = {}
    with rationales_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            match = RATIONALE_ROW.fullmatch(row["base_text"].strip())
            if match:
                targets, clue, target = match.groups()
                key = tuple(map(normalized, (target, clue, row["output"])))
                target_counts.setdefault(key, set()).add(len(ast.literal_eval(targets)))

    examples = {}
    with guesses_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if normalized(row["output"]) != "true":
                continue
            context, _, clue = row["base_text"].rpartition(", hint: ")
            context, _, target = context.rpartition(", target: ")
            _, separator, rationale = context.partition(", rationale: ")
            fields = tuple(" ".join(text.split()) for text in (target, clue, rationale))
            key = tuple(map(normalized, fields))
            # The released task tables lack a shared turn ID. Reject ambiguous joins.
            if (
                separator and all(fields) and key[0] not in held_out
                and target_counts.get(key) == {1} and len(fields[2]) <= 180
            ):
                examples.setdefault(key[:2], dict(zip(("target", "clue", "rationale"), fields)))
    return list(examples.values())


def rank_examples(word, examples, vectors):
    query = vectors[normalized(word)]
    ranked = []
    for example in examples:
        vector = vectors[normalized(example["target"])]
        similarity = sum(a * b for a, b in zip(query, vector, strict=True)) / (
            hypot(*query) * hypot(*vector)
        )
        ranked.append({**example, "similarity": similarity})
    chosen = []
    targets, clues = set(), set()
    for example in sorted(ranked, key=lambda row: -row["similarity"]):
        target, clue = normalized(example["target"]), normalized(example["clue"])
        if target not in targets and clue not in clues:
            chosen.append(example)
            targets.add(target)
            clues.add(clue)
        if len(chosen) == 3:
            break
    if len(chosen) < 2:
        raise ValueError(f"Fewer than two distinct human examples for {word!r}")
    return chosen


async def prepare(args):
    cases = load_cases(args.cases)
    held_out = {normalized(case.secret_word) for case in cases}
    examples = load_human_examples(args.rationales, args.correct_guesses, held_out)
    if len({normalized(row["target"]) for row in examples}) < 2:
        raise ValueError("The supplied Cultural Codes files yielded too few eligible targets.")

    settings = Settings(_env_file=None)
    texts = sorted(held_out | {normalized(row["target"]) for row in examples})
    vectors = {}
    async with httpx.AsyncClient(timeout=30) as transport:
        client = InferenceClient(settings, http_client=transport)
        for start in range(0, len(texts), 32):
            batch = texts[start:start + 32]
            vectors.update(zip(batch, await client.embed(batch), strict=True))

    artifact = {
        "source": "https://github.com/SALT-NLP/codenames",
        "source_sha256": {
            "target_rationales": sha256(args.rationales.read_bytes()).hexdigest(),
            "correct_guesses": sha256(args.correct_guesses.read_bytes()).hexdigest(),
        },
        "embedding_model": settings.embedding_model_name,
        "examples_by_word": {
            normalized(case.secret_word): rank_examples(case.secret_word, examples, vectors)
            for case in cases
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(artifact, stream, indent=2, ensure_ascii=False)
    print(f"Froze examples for {len(held_out)} evaluation words in {args.output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rationales", required=True, type=Path)
    parser.add_argument("--correct-guesses", required=True, type=Path)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", required=True, type=Path)
    asyncio.run(prepare(parser.parse_args()))


if __name__ == "__main__":
    main()
