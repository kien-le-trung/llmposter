import asyncio
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
import logging
import random
from random import choice
import re
from typing import Literal
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import (
    ClueModel, DebateThoughtModel, ImposterClueExampleModel, NonImposterClueExampleModel,
    VoteModel, WordFeedbackModel,
)
from app.db.session import SessionLocal
from app.services import latency
from app.services.agents import discussion as chat
from app.services.agents.clue_agent import ClueContext, run_clue
from app.services.agents.clue_retrieval import (
    NonImposterClueExample, retrieve_clue_examples, retrieve_non_imposter_examples,
)
from app.services.agents.strategy_loader import (
    PROMPT_TECHNIQUES,
    normalize_prompt_technique,
)
from app.services.agents.inference import AgentConfig
from app.services.agents.inference import InferenceClient, InferenceServiceError
from app.services.agents.runtime_agents import get_runtime_agent_config, list_runtime_agent_configs
from app.services.voting.schemas import VoteProgressResponse, VoteResponse
from app.services.voting.voting import submit_round_vote
from app.services.word_bank import find_word_topic, normalize_topic, select_random_word, topic_mentions_word

from app.services.game.schemas import (
    AgentTurnResponse, TurnResponse, PlayerResponse, RoundResponse,
    CreateRoundRequest, VoteRequest, SubmitClueRequest,
    SubmitDiscussionComment, SubmitWordFeedback, WordFeedbackResponse,
    ReplayAgent, ReplayThought, ReplaySuspectedPlayer, RoundReplayResponse,
)
from app.services.game.state import (
    RoundState, ROUNDS, ACTIVE_GENERATION_ROUNDS, HUMAN_PLAYER_ID,
)

ROUND_PLAYER_NAMES = (
    "Maya", "Alex", "Jordan", "Priya", "Leo", "Sofia", "Noah", "Amara",
    "Ethan", "Isabel", "Omar", "Chloe", "Felix", "Nina", "Luca", "Zoe",
    "Arjun", "Elena", "Theo", "Aisha", "Sam", "Clara", "Miles", "Yuna",
    "Jamie", "Leila", "Oscar", "Iris", "Ravi", "Freya", "Daniel", "Naomi",
)

OPENING_PROMPT = "Give your clue now."
MAX_DUPLICATE_RETRIES = 2
logger = logging.getLogger(__name__)


class GameError(Exception):
    """A gameplay failure whose transport representation belongs to the caller."""

    def __init__(
        self,
        kind: Literal["not_found", "invalid_input", "conflict", "configuration", "unavailable"],
        message: str,
    ) -> None:
        super().__init__(message)
        self.kind = kind


def round_state_to_round_response(round_state: RoundState) -> RoundResponse:
    chat.expire_discussion(round_state)
    human_is_imposter = round_state.imposter_player_id == HUMAN_PLAYER_ID
    player_names_by_id = get_player_names_by_id_from_round(round_state)
    current_player_id = round_state.playing_order[round_state.current_player_index] if round_state.current_player_index < len(round_state.playing_order) else None
    return RoundResponse(
        id=round_state.id,
        visible_word=None if human_is_imposter else round_state.secret_word,
        topic=round_state.topic,
        imposter_hint=round_state.topic if human_is_imposter else None,
        user_role="imposter" if human_is_imposter else "player",
        prompt_technique=round_state.prompt_technique,
        status=round_state.status,
        playing_order=[
            PlayerResponse(
                id=player_id,
                name=player_names_by_id.get(player_id, player_id),
                kind="human" if player_id == HUMAN_PLAYER_ID else "agent",
            )
            for player_id in round_state.playing_order
        ],
        current_player_id=current_player_id,
        current_player_name=(
            player_names_by_id.get(current_player_id) if current_player_id is not None else None
        ),
        discussion=round_state.discussion,
        turns=round_state.turns,
        created_at=round_state.created_at,
    )


def reveal_available_clues(state: RoundState) -> None:
    opening_turn = get_or_create_opening_turn(state)
    while state.current_player_index < len(state.playing_order):
        player_id = state.playing_order[state.current_player_index]
        if player_id in state._skipped_clue_ids:
            state.current_player_index += 1
            continue
        clue = state.completed_clues.get(player_id)
        if clue is None:
            state.status = (
                "awaiting_human_clue" if player_id == HUMAN_PLAYER_ID else "generating_clues"
            )
            return
        if not any(response.agent_id == player_id for response in opening_turn.responses):
            opening_turn.responses.append(clue)
            latency.emit("clue_revealed", round_id=state.id, phase="clues",
                         agent_id=player_id, turn_id=f"clue:{player_id}")
        state.current_player_index += 1
    chat.open_discussion(state)


async def continue_clue_generation(
    round_id: str,
    agents: list[AgentConfig],
    settings: Settings,
    http_client=None,
) -> None:
    if round_id in ACTIVE_GENERATION_ROUNDS:
        return
    state = ROUNDS.get(round_id)
    if state is None:
        return
    ACTIVE_GENERATION_ROUNDS.add(round_id)
    try:
        await _run_clue_generation(state, agents, settings, http_client=http_client)
    finally:
        ACTIVE_GENERATION_ROUNDS.discard(round_id)


async def _run_clue_generation(
    state: RoundState,
    agents: list[AgentConfig],
    settings: Settings,
    http_client=None,
) -> None:
    if state.current_player_index >= len(state.playing_order):
        return
    with SessionLocal() as db:
        agents_by_id = {agent.id: agent for agent in agents}
        existing_ids = state.completed_clues.keys() | state._pending_clues.keys() | state._skipped_clue_ids
        limit = settings.llm_config.max_concurrent_requests
        if limit is None:
            limit = 1 if "localhost:8888" in settings.llm_config.chat_url else len(agents)

        client = InferenceClient(settings, max_concurrent_requests=max(1, limit), http_client=http_client)
        tasks: dict[asyncio.Task[AgentTurnResponse], str] = {}
        non_imposters = [
            agent for agent in agents
            if agent.id != state.imposter_player_id and agent.id not in existing_ids
        ]
        lookup = None
        if settings.non_imposter_clue_rag_enabled and (
            non_imposters or any(pid != state.imposter_player_id for pid in state._pending_clues)
        ):
            lookup = asyncio.create_task(
                retrieve_non_imposter_examples(state.id, state.secret_word, client),
            )

        async def generate_non_imposter_clue(agent: AgentConfig) -> AgentTurnResponse:
            if lookup is None:
                return await generate_agent_clue(state, agent, [], client=client)
            return await generate_agent_clue(
                state, agent, [], client=client, non_imposter_examples=await lookup,
            )

        for agent in non_imposters:
            tasks[asyncio.create_task(generate_non_imposter_clue(agent))] = agent.id

        imposter_task_started = state.imposter_player_id in existing_ids
        try:
            while True:
                reveal_available_clues(state)
                chat.ensure_discussion_tasks(state, agents, settings, http_client=http_client)
                if state.current_player_index >= len(state.playing_order):
                    break

                player_id = state.playing_order[state.current_player_index]
                preceding = list(get_or_create_opening_turn(state).responses)
                is_imposter = player_id == state.imposter_player_id
                if response := state._pending_clues.pop(player_id, None):
                    earlier_clues = tuple(r.agent_response for r in preceding)
                    earlier_keys = {_clue_key(clue) for clue in earlier_clues}
                    if _clue_key(response.agent_response) in earlier_keys:
                        response = await _regenerate_duplicate(
                            state, agents_by_id[player_id], preceding, earlier_clues,
                            client=client, lookup=lookup,
                        )
                        if response is None:
                            state._skipped_clue_ids.add(player_id)
                            continue
                    db.add(ClueModel(
                        id=str(uuid4()), round_id=state.id, player_id=player_id,
                        player_name=response.agent_name, clue=response.agent_response,
                        inference_mode=response.inference_mode, sequence=1,
                    ))
                    if is_imposter:
                        db.add(ImposterClueExampleModel(
                            round_id=state.id,
                            hint=state.topic,
                            previous_clues=list(earlier_clues),
                            clue=response.agent_response,
                            is_opening=not earlier_clues,
                        ))
                    else:
                        db.add(NonImposterClueExampleModel(
                            round_id=state.id, player_id=player_id,
                            secret_word=state.secret_word, clue=response.agent_response,
                        ))
                    with latency.span("clue_persistence", round_id=state.id, phase="clues"):
                        db.commit()
                    state.completed_clues[player_id] = response
                    latency.emit("clue_persisted", round_id=state.id, phase="clues",
                                 agent_id=player_id, turn_id=f"clue:{player_id}")
                    continue

                if is_imposter and player_id != HUMAN_PLAYER_ID and not imposter_task_started:
                    task = asyncio.create_task(
                        generate_agent_clue(state, agents_by_id[player_id], preceding, client=client),
                    )
                    tasks[task] = player_id
                    imposter_task_started = True
                if not tasks:
                    break
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    state._pending_clues[tasks.pop(task)] = task.result()
        except (InferenceServiceError, SQLAlchemyError, KeyError, ValueError):
            state.status = "generation_failed"
        finally:
            remaining = [*tasks, lookup] if lookup is not None else list(tasks)
            for task in remaining:
                if not task.done():
                    task.cancel()
            if remaining:
                await asyncio.gather(*remaining, return_exceptions=True)


def _clue_key(clue: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[^\W_]+", clue.casefold()))


async def _regenerate_duplicate(
    state: RoundState,
    agent: AgentConfig,
    preceding: list[AgentTurnResponse],
    earlier_clues: tuple[str, ...],
    *,
    client: InferenceClient,
    lookup: asyncio.Task[tuple[NonImposterClueExample, ...]] | None,
) -> AgentTurnResponse | None:
    earlier_keys = {_clue_key(clue) for clue in earlier_clues}
    examples = await lookup if lookup is not None and agent.id != state.imposter_player_id else ()
    outcome = "duplicate"
    for attempt in range(1, MAX_DUPLICATE_RETRIES + 1):
        try:
            replacement = await generate_agent_clue(
                state, agent, preceding, client=client,
                non_imposter_examples=examples, avoid_clues=earlier_clues,
            )
            outcome = "duplicate" if _clue_key(replacement.agent_response) in earlier_keys else "accepted"
        except InferenceServiceError:
            outcome = "inference_error"
        latency.emit("clue_regeneration", round_id=state.id, phase="clues",
                     agent_id=agent.id, attempt=attempt, outcome=outcome)
        if outcome == "accepted":
            return replacement
    logger.warning("Skipped duplicate clue for round %s, player %s after %d retries (%s).",
                   state.id, agent.id, MAX_DUPLICATE_RETRIES, outcome)
    return None


async def generate_agent_clue(
    round_state: RoundState,
    agent: AgentConfig,
    previous_responses: list[AgentTurnResponse],
    *, client: InferenceClient,
    non_imposter_examples: tuple[NonImposterClueExample, ...] = (),
    avoid_clues: tuple[str, ...] = (),
) -> AgentTurnResponse:
    with latency.span("clue_graph", round_id=round_state.id, phase="clues",
                      agent_id=agent.id, turn_id=f"clue:{agent.id}"):
        imposter = agent.id == round_state.imposter_player_id
        context = ClueContext(
            secret_word=None if imposter else round_state.secret_word,
            topic=round_state.topic,
            previous_clues=tuple(
                (round_state.player_names_by_id[r.agent_id], r.agent_response)
                for r in previous_responses
            ) if imposter else (),
            prompt_technique=round_state.prompt_technique,
            your_id=agent.id,
            your_name=round_state.player_names_by_id[agent.id],
            players=tuple(
                (pid, round_state.player_names_by_id[pid]) for pid in round_state.playing_order
            ),
            non_imposter_examples=non_imposter_examples if not imposter else (),
            avoid_clues=avoid_clues,
            human_examples=(
                client.settings._human_clue_examples.get(round_state.secret_word.casefold(), ())
                if not imposter else ()
            ),
        )
        if imposter and client.settings.imposter_clue_rag_enabled:
            examples = await retrieve_clue_examples(
                round_state.id, round_state.topic,
                tuple(clue for _, clue in context.previous_clues), client,
            )
            context = replace(context, examples=examples)
        result = await run_clue(context, agent, client)
        return AgentTurnResponse(
            agent_id=agent.id, agent_name=round_state.player_names_by_id[agent.id],
            agent_response=result["clue"], inference_mode=result["inference_mode"],
        )


def get_or_create_opening_turn(round_state: RoundState) -> TurnResponse:
    if round_state.turns:
        return round_state.turns[0]

    opening_turn = TurnResponse(
        id=str(uuid4()),
        sequence=1,
        user_prompt=OPENING_PROMPT,
        responses=[],
        created_at=datetime.now(UTC),
    )
    round_state.turns.append(opening_turn)
    return opening_turn


def get_player_names_by_id_from_round(round_state: RoundState) -> dict[str, str]:
    return dict(round_state.player_names_by_id)


def select_round_word(
    payload: CreateRoundRequest | None,
    settings: Settings,
) -> tuple[str, str]:
    if not (payload and payload.secret_word) and settings.word_selection_mode != "fixed":
        return select_random_word()
    secret_word = payload.secret_word if payload and payload.secret_word else settings.fixed_secret_word
    topic = payload.topic if payload else None
    if topic is None and secret_word.strip().casefold() == settings.fixed_secret_word.strip().casefold():
        topic = settings.fixed_topic
    topic = normalize_topic(topic if topic is not None else find_word_topic(secret_word) or "")
    if not topic:
        raise GameError("invalid_input", "Provide a broader topic for a custom word outside the word bank.")
    if topic_mentions_word(topic, secret_word):
        raise GameError("invalid_input", "The topic cannot contain the secret word.")
    return secret_word, topic


async def create_round(
    payload: CreateRoundRequest | None,
    settings: Settings,
    db: Session,
    http_client=None,
    *,
    schedule: Callable[..., None],
) -> RoundResponse:
    agents = list_runtime_agent_configs(db, settings)
    if not agents:
        raise GameError("configuration", "No agents configured")

    include_human = payload.include_human if payload is not None else True
    player_ids = [agent.id for agent in agents]
    if include_human:
        player_ids.insert(0, HUMAN_PLAYER_ID)

    playing_order = player_ids.copy()
    random.shuffle(playing_order)

    name_pool = random.sample(ROUND_PLAYER_NAMES, len(ROUND_PLAYER_NAMES))
    player_names_by_id = {
        player_id: name_pool[index % len(name_pool)] + (
            f" {index // len(name_pool) + 1}" if index >= len(name_pool) else ""
        )
        for index, player_id in enumerate(player_ids)
    }
    if include_human and payload is not None and payload.human_name is not None:
        player_names_by_id[HUMAN_PLAYER_ID] = payload.human_name
        used_names = {payload.human_name.casefold()}
        for agent in agents:
            base = player_names_by_id[agent.id]
            name = base
            suffix = 2
            while name.casefold() in used_names:
                name = f"{base} {suffix}"
                suffix += 1
            player_names_by_id[agent.id] = name
            used_names.add(name.casefold())

    secret_word, topic = select_round_word(payload, settings)
    prompt_technique = (
        payload.prompt_technique.strip()
        if payload is not None and payload.prompt_technique is not None
        else settings.clue_prompt_technique
    )
    normalized_prompt_technique = normalize_prompt_technique(prompt_technique)
    if prompt_technique.lower() not in PROMPT_TECHNIQUES:
        raise GameError(
            "invalid_input",
            (
                "Unknown prompt technique. Allowed values: "
                f"{', '.join(PROMPT_TECHNIQUES)}"
            ),
        )
    round_state = RoundState(
        id=str(uuid4()),
        secret_word=secret_word,
        topic=topic,
        imposter_player_id=choice(player_ids),
        status="generating_clues",
        playing_order=playing_order,
        player_names_by_id=player_names_by_id,
        prompt_technique=normalized_prompt_technique,
        current_player_index=0,
        turns=[],
        created_at=datetime.now(UTC),
        include_human=include_human,
        discussion=chat.DiscussionState(),
        discussion_duration_seconds=settings.discussion_duration_seconds,
    )
    # Store the round state in memory
    ROUNDS[round_state.id] = round_state
    latency.emit("round_created", round_id=round_state.id, phase="clues",
                 playing_order=playing_order, imposter_player_id=round_state.imposter_player_id,
                 discussion_seconds=round_state.discussion_duration_seconds)

    # Let the caller register background work with its own scheduler.
    schedule(
        continue_clue_generation,
        round_state.id,
        agents,
        settings,
        http_client,
    )

    return round_state_to_round_response(round_state)


async def submit_word_feedback(
    round_id: str, payload: SubmitWordFeedback, db: Session,
) -> WordFeedbackResponse:
    state = ROUNDS.get(round_id)
    if state is None:
        raise GameError("not_found", "Round not found.")
    if not state.include_human:
        raise GameError("conflict", "Word feedback requires a human player.")
    if state.status not in {"discussion", "ready_to_vote", "complete"}:
        raise GameError("conflict", "Word feedback is available after debate begins.")

    async with state.discussion._lock:
        try:
            feedback = db.get(WordFeedbackModel, round_id)
            if feedback is None:
                imposter = state.imposter_player_id == HUMAN_PLAYER_ID
                feedback = WordFeedbackModel(
                    round_id=round_id,
                    secret_word=state.secret_word,
                    given_word=state.topic if imposter else state.secret_word,
                    user_role="imposter" if imposter else "player",
                    answer=payload.answer,
                )
                db.add(feedback)
            else:
                feedback.answer = payload.answer
            db.commit()
        except SQLAlchemyError as exc:
            db.rollback()
            raise GameError("unavailable", "Could not save word feedback. Please try again.") from exc
    return WordFeedbackResponse(round_id=round_id, answer=payload.answer)


async def get_round(round_id: str) -> RoundResponse:
    round_state = ROUNDS.get(round_id)
    if round_state is None:
        raise GameError("not_found", "Unknown round")
    return round_state_to_round_response(round_state)


async def get_round_replay(round_id: str, db: Session) -> RoundReplayResponse:
    round_state = ROUNDS.get(round_id)
    if round_state is None:
        raise GameError("not_found", "Unknown round")
    if round_state.status != "complete":
        raise GameError("conflict", "Replay is available after the round is complete")

    names = get_player_names_by_id_from_round(round_state)
    agents = [ReplayAgent(
        player_id=player_id,
        player_name=names[player_id],
        role="imposter" if player_id == round_state.imposter_player_id else "regular",
    ) for player_id in round_state.playing_order if player_id != HUMAN_PLAYER_ID]
    rows = db.scalars(select(DebateThoughtModel).where(
        DebateThoughtModel.round_id == round_id,
    ).order_by(DebateThoughtModel.created_at, DebateThoughtModel.agent_id,
               DebateThoughtModel.memory_version)).all()
    thoughts = [ReplayThought(
        agent_id=row.agent_id,
        agent_name=row.agent_name,
        role=row.role,
        memory_version=row.memory_version,
        processed_through=row.processed_through,
        created_at=row.created_at,
        probabilities=row.probabilities,
        suspicions=[ReplaySuspectedPlayer(
            player_id=entry["player_id"],
            player_name=names.get(entry["player_id"], entry["player_id"]),
            text=entry["text"],
            evidence=entry.get("evidence", []),
        ) for entry in row.suspicions],
    ) for row in rows]
    return RoundReplayResponse(
        round_id=round_id,
        agents=agents,
        messages=round_state.discussion.messages,
        thoughts=thoughts,
    )


async def submit_clue(
    round_id: str,
    payload: SubmitClueRequest,
    db: Session,
    settings: Settings,
    http_client=None,
    *,
    schedule: Callable[..., None],
) -> RoundResponse:
    round_state = ROUNDS.get(round_id)
    if round_state is None:
        raise GameError("not_found", "Unknown round")

    if HUMAN_PLAYER_ID not in round_state.playing_order:
        raise GameError("conflict", "Round has no human participant")
    chat.expire_discussion(round_state)
    if round_state.status != "awaiting_human_clue":
        raise GameError("conflict", "Round is not waiting for a human clue")

    current_player_id = round_state.playing_order[round_state.current_player_index] if round_state.current_player_index < len(round_state.playing_order) else None
    if current_player_id != HUMAN_PLAYER_ID:
        raise GameError("conflict", "It is not the human player's turn")

    human_clue = payload.clue.strip()
    if not human_clue:
        raise GameError("invalid_input", "Human clue cannot be blank")

    human_response = AgentTurnResponse(
        agent_id=HUMAN_PLAYER_ID, agent_name=round_state.player_names_by_id[HUMAN_PLAYER_ID],
        agent_response=human_clue, inference_mode="human",
    )
    round_state.completed_clues[HUMAN_PLAYER_ID] = human_response
    db.add(ClueModel(
        id=str(uuid4()), round_id=round_id, player_id=HUMAN_PLAYER_ID,
        player_name=round_state.player_names_by_id[HUMAN_PLAYER_ID], clue=human_clue, inference_mode=None,
        sequence=1,
    ))
    reveal_available_clues(round_state)
    db.commit()
    agents = list_runtime_agent_configs(db, settings)
    chat.ensure_discussion_tasks(round_state, agents, settings, http_client=http_client)
    schedule(continue_clue_generation, round_id, agents, settings, http_client)
    return round_state_to_round_response(round_state)


async def get_vote_progress(round_id: str) -> VoteProgressResponse:
    state = ROUNDS.get(round_id)
    if state is None:
        raise GameError("not_found", "Unknown round")
    collection = state.discussion._vote_collection
    if collection is None:
        return VoteProgressResponse(voted_agent_id=None, agent_votes=[], pending_agent_ids=[])
    return VoteProgressResponse(
        voted_agent_id=collection.human_target_id,
        agent_votes=[collection.ready[voter] for voter in collection.voter_ids if voter in collection.ready],
        pending_agent_ids=[voter for voter in collection.voter_ids if voter not in collection.ready],
    )


async def vote(
    round_id: str,
    payload: VoteRequest,
    db: Session,
    settings: Settings,
    http_client=None,
) -> VoteResponse:
    round_state = ROUNDS.get(round_id)
    if round_state is None:
        raise GameError("not_found", "Unknown round")

    voted_agent = (
        get_runtime_agent_config(db, payload.agent_id, settings)
        if payload.agent_id is not None
        else None
    )
    if payload.agent_id is not None and (
        voted_agent is None or payload.agent_id not in round_state.playing_order
    ):
        raise GameError("not_found", "Unknown agent")

    chat.expire_discussion(round_state)
    if round_state.status != "ready_to_vote":
        raise GameError("conflict", "Round is not ready for voting")

    round_has_human = HUMAN_PLAYER_ID in round_state.playing_order
    if not round_has_human and payload.agent_id is not None:
        raise GameError("invalid_input", "AI-only rounds do not accept a human vote")
    if round_has_human and payload.agent_id is None:
        raise GameError("invalid_input", "A human vote agent_id is required")

    agents = list_runtime_agent_configs(db, settings)
    async with round_state.discussion._lock:
        if round_state.discussion._voting or round_state.status != "ready_to_vote":
            raise GameError("conflict", "Voting already in progress or complete")
        collection = round_state.discussion._vote_collection
        if collection is None:
            round_state.discussion._vote_collection = chat.VoteCollection(
                payload.agent_id, tuple(agent.id for agent in agents),
            )
        elif collection.human_target_id != payload.agent_id:
            raise GameError("conflict", "Your vote is locked. Retry with the same selection.")
        round_state.discussion._voting = True
    try:
        with latency.span("voting_graph", round_id=round_id, phase="voting"):
            result = await submit_round_vote(round_state, agents, voted_agent, settings, http_client=http_client)
        names_by_id = get_player_names_by_id_from_round(round_state)
        if HUMAN_PLAYER_ID in round_state.playing_order:
            db.add(VoteModel(
                id=str(uuid4()), round_id=round_id, voter_id=HUMAN_PLAYER_ID,
                voter_name=names_by_id[HUMAN_PLAYER_ID], voted_for_id=result.voted_agent_id,
                voted_for_name=result.voted_agent_name, raw_vote=None, inference_mode=None,
            ))
        for agent_vote in result.agent_votes:
            target_id = agent_vote.voted_for if agent_vote.voted_for in names_by_id else None
            db.add(VoteModel(
                id=str(uuid4()), round_id=round_id, voter_id=agent_vote.voter_agent_id,
                voter_name=agent_vote.voter_agent_name, voted_for_id=target_id,
                voted_for_name=names_by_id.get(target_id) if target_id else None,
                raw_vote=agent_vote.voted_for, inference_mode=agent_vote.inference_mode,
            ))
        db.add(VoteModel(
            id=str(uuid4()), round_id=round_id, voter_id="group", voter_name="Group",
            voted_for_id=result.group_voted_player_id,
            voted_for_name=result.group_voted_player_name, raw_vote=None,
            inference_mode="tally", imposter_won=result.imposter_won,
            round_winner=result.round_winner,
        ))
        with latency.span("vote_persistence", round_id=round_id, phase="voting"):
            db.commit()
        round_state.status = "complete"
        latency.emit("round_complete", round_id=round_id, phase="voting")
        return result
    except InferenceServiceError as exc:
        raise GameError("unavailable", "Voting inference failed; please retry") from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise GameError("unavailable", "Vote persistence failed; please retry") from exc
    finally:
        round_state.discussion._voting = False


async def submit_discussion_comment(
    round_id: str,
    payload: SubmitDiscussionComment,
    db: Session,
) -> RoundResponse:
    state = ROUNDS.get(round_id)
    if state is None:
        raise GameError("not_found", "Unknown round")
    if HUMAN_PLAYER_ID not in state.playing_order:
        raise GameError("conflict", "Round has no human participant")
    async with state.discussion._lock:
        chat.expire_discussion(state)
        if state.status != "discussion":
            raise GameError("conflict", "Discussion is closed")
        if not payload.text.strip():
            raise GameError("invalid_input", "Comment cannot be blank")
        recipient = None
        if payload.reply_to is not None:
            recipient = chat.reply_source_author(state, payload.reply_to)
            if recipient is None or recipient == HUMAN_PLAYER_ID:
                raise GameError("invalid_input", "Choose another player's clue or discussion message to reply to")
        chat.publish_comment(state, HUMAN_PLAYER_ID, payload.text.strip(), "human", db,
                             recipient_player_id=recipient, reply_to=payload.reply_to)
    return round_state_to_round_response(state)
