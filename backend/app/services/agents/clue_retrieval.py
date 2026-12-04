"""Index and retrieve worked clue examples from separate role-specific pools."""

import asyncio
import json
import math
from dataclasses import dataclass
from typing import TypeVar

import httpx
from sqlalchemy import Select, inspect, or_, select
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.db.models import ImposterClueExampleModel, NonImposterClueExampleModel, VoteModel
from app.db.session import SessionLocal
from app.services import latency
from app.services.agents.inference import EMBEDDING_DIMENSIONS, InferenceClient, InferenceServiceError

INDEX_BATCH_SIZE = 32
MIN_SIMILARITY = 0.60
MAX_EXAMPLES = 3
QUERY_TIMEOUT_SECONDS = 1
ExampleRow = TypeVar("ExampleRow", ImposterClueExampleModel, NonImposterClueExampleModel)


@dataclass(frozen=True)
class ClueExample:
    hint: str
    previous_clues: tuple[str, ...]
    clue: str


@dataclass(frozen=True)
class NonImposterClueExample:
    secret_word: str
    clue: str


def _visible_context(hint: str, previous_clues: tuple[str, ...] | list[str]) -> str:
    return json.dumps({"hint": hint, "previous_clues": previous_clues}, ensure_ascii=False)


def _winning_examples(model: type[ExampleRow], *, imposter_won: bool):
    return select(model).join(VoteModel, VoteModel.round_id == model.round_id).where(
        VoteModel.voter_id == "group", VoteModel.imposter_won.is_(imposter_won),
    )


def _rank_examples(
    statement: Select[tuple[ExampleRow]], query: list[float], excluded_clues: tuple[str, ...],
) -> tuple[ExampleRow, ...]:
    query_norm = math.hypot(*query)
    ranked = []
    with SessionLocal() as db:
        for row in db.scalars(statement.execution_options(yield_per=64)):
            vector = row.embedding
            if vector is None or len(vector) != EMBEDDING_DIMENSIONS:
                continue
            norm = math.hypot(*vector)
            if not norm or not math.isfinite(norm):
                continue
            score = math.fsum(a * b for a, b in zip(query, vector)) / (query_norm * norm)
            if score >= MIN_SIMILARITY:
                ranked.append((score, row))
    examples = []
    seen = {clue.strip().casefold() for clue in excluded_clues}
    seen_rounds = set()
    for _, example in sorted(ranked, key=lambda item: -item[0]):
        clue_key = example.clue.strip().casefold()
        if clue_key not in seen and example.round_id not in seen_rounds:
            examples.append(example)
            seen.add(clue_key)
            seen_rounds.add(example.round_id)
        if len(examples) == MAX_EXAMPLES:
            break
    return tuple(examples)


async def retrieve_clue_examples(
    round_id: str, hint: str, previous_clues: tuple[str, ...], client: InferenceClient,
) -> tuple[ClueExample, ...]:
    model = ImposterClueExampleModel
    statement = _winning_examples(model, imposter_won=True).where(
        model.round_id != round_id,
        model.is_opening == (not previous_clues),
        model.embedding_model == client.settings.embedding_model_name,
        model.embedding.is_not(None),
    ).order_by(model.round_id)
    rows = await _retrieve_examples(
        round_id, statement, _visible_context(hint, previous_clues), previous_clues, client,
    )
    return tuple(ClueExample(row.hint, tuple(row.previous_clues), row.clue) for row in rows)


async def retrieve_non_imposter_examples(
    round_id: str, secret_word: str, client: InferenceClient,
) -> tuple[NonImposterClueExample, ...]:
    model = NonImposterClueExampleModel
    statement = _winning_examples(model, imposter_won=False).where(
        model.round_id != round_id,
        model.embedding_model == client.settings.embedding_model_name,
        model.embedding.is_not(None),
    ).order_by(model.round_id, model.player_id)
    rows = await _retrieve_examples(round_id, statement, secret_word, (), client)
    return tuple(NonImposterClueExample(row.secret_word, row.clue) for row in rows)


async def _retrieve_examples(
    round_id: str, statement: Select[tuple[ExampleRow]], context: str,
    excluded_clues: tuple[str, ...], client: InferenceClient,
) -> tuple[ExampleRow, ...]:
    with latency.span("clue_retrieval", round_id=round_id, phase="clues") as timing:
        try:
            async with asyncio.timeout(QUERY_TIMEOUT_SECONDS):
                query, = await client.embed([context])
                examples = await asyncio.to_thread(_rank_examples, statement, query, excluded_clues)
        except (TimeoutError, InferenceServiceError, SQLAlchemyError) as exc:
            timing.update(match_count=0, fallback_reason=type(exc).__name__)
            return ()
        timing.update(match_count=len(examples), fallback_reason=None if examples else "no_match")
        return examples


async def index_clue_examples(client: InferenceClient) -> int:
    return await _index_examples(
        client, ImposterClueExampleModel, imposter_won=True,
        context=lambda row: _visible_context(row.hint, row.previous_clues),
    )


async def index_non_imposter_examples(client: InferenceClient) -> int:
    return await _index_examples(
        client, NonImposterClueExampleModel, imposter_won=False, context=lambda row: row.secret_word,
    )


async def _index_examples(client: InferenceClient, model, *, imposter_won: bool, context) -> int:
    model_name = client.settings.embedding_model_name
    statement = _winning_examples(model, imposter_won=imposter_won).where(or_(
        model.embedding.is_(None), model.embedding_model.is_(None), model.embedding_model != model_name,
    )).order_by(*inspect(model).primary_key).limit(INDEX_BATCH_SIZE)
    indexed = 0
    while True:
        with SessionLocal() as db:
            rows = list(db.scalars(statement))
            batch = [(inspect(row).identity, context(row)) for row in rows]
        if not batch:
            return indexed
        contexts = list(dict.fromkeys(text for _, text in batch))
        embeddings = dict(zip(contexts, await client.embed(contexts), strict=True))
        with SessionLocal() as db:
            for identity, text in batch:
                row = db.get(model, identity)
                if row is not None:
                    row.embedding = embeddings[text]
                    row.embedding_model = model_name
                    indexed += 1
            db.commit()


async def _main():
    async with httpx.AsyncClient(timeout=20) as transport:
        client = InferenceClient(get_settings(), http_client=transport)
        indexed = await index_clue_examples(client)
        print(f"Indexed {indexed} imposter clue examples.")
        indexed = await index_non_imposter_examples(client)
        print(f"Indexed {indexed} non-imposter clue examples.")


if __name__ == "__main__":
    try:
        asyncio.run(_main())
    except (InferenceServiceError, SQLAlchemyError):
        raise SystemExit("Indexing failed. Check database connectivity and embedding settings.") from None
