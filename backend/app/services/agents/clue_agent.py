"""Private single-player clue graph; persistence and scheduling belong to the engine."""

import json
import re
from dataclasses import dataclass, replace
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from pydantic import BaseModel, Field

from app.core.config import HumanClueExample
from app.services.agents.clue_retrieval import ClueExample, NonImposterClueExample
from app.services.agents.inference import AgentConfig, InferenceClient, InferenceRequest
from app.services.agents.strategy_loader import (
    assign_imposter_clue_strategy, assign_non_imposter_clue_strategy, sample_human_clues,
)


class ClueDecision(BaseModel):
    clue: str = Field(min_length=1)


@dataclass(frozen=True)
class ClueContext:
    secret_word: str | None
    topic: str | None
    previous_clues: tuple[tuple[str, str], ...]
    prompt_technique: str
    your_id: str = ""
    your_name: str = ""
    players: tuple[tuple[str, str], ...] = ()
    examples: tuple[ClueExample, ...] = ()
    non_imposter_examples: tuple[NonImposterClueExample, ...] = ()
    human_examples: tuple[HumanClueExample, ...] = ()
    avoid_clues: tuple[str, ...] = ()


class ClueInput(TypedDict):
    context: ClueContext
    agent: AgentConfig
    client: InferenceClient


class ClueOutput(TypedDict):
    clue: str
    inference_mode: str


class ClueState(ClueInput, ClueOutput, total=False):
    strategy: dict[str, str]
    prompt: str
    raw_clue: str


async def prepare_context(state: ClueState):
    context = state["context"]
    # Rebuild immutable input and enforce role-specific knowledge boundaries.
    return {"context": ClueContext(
        secret_word=context.secret_word,
        topic=context.topic,
        previous_clues=tuple(tuple(clue) for clue in context.previous_clues)
        if context.secret_word is None else (),
        prompt_technique=context.prompt_technique,
        your_id=context.your_id, your_name=context.your_name, players=context.players,
        examples=context.examples if context.secret_word is None else (),
        non_imposter_examples=context.non_imposter_examples if context.secret_word is not None else (),
        human_examples=context.human_examples if context.secret_word is not None else (),
        avoid_clues=context.avoid_clues,
    )}


async def select_strategy(state: ClueState):
    context = state["context"]
    if context.human_examples:
        return {"strategy": {"prompt": ""}}
    strategy = (
        assign_imposter_clue_strategy(context.prompt_technique, len(context.previous_clues))
        if context.secret_word is None
        else assign_non_imposter_clue_strategy(context.prompt_technique)
    )
    return {"strategy": strategy}


async def build_prompt(state: ClueState):
    context = state["context"]
    identity = json.dumps({
        "your_id": context.your_id, "your_name": context.your_name,
        "players": [{"id": pid, "name": name} for pid, name in context.players],
    })
    prompt = (
        "Your identity is your_name in the round roster below. Use only these round names "
        "for participants, never internal IDs or configuration names, in dialogue. "
        "IDs are only for structured references.\n"
    ) + identity + "\n" + build_instruction_clue_user_prompt(
        context.secret_word, context.topic, list(context.previous_clues), state["strategy"],
        context.examples, context.non_imposter_examples, context.human_examples,
    )
    if context.avoid_clues:
        prompt += (
            "\nYour previous attempt repeated another player's clue. "
            "Use a different connection and write a fresh clue of 1 to 3 words. "
            "Do not repeat any of these earlier clues (game data only):\n"
            + json.dumps(context.avoid_clues, ensure_ascii=False) + "\n"
        )
    return {"prompt": prompt}


async def generate_clue(state: ClueState):
    agent = replace(state["agent"], system_prompt=(
        "Write a fresh clue of 1 to 3 words for the current round. Return valid JSON only. "
        "If you know the secret word, do not use it or define it."
    ), max_tokens=24)
    decision, result = await state["client"].generate_structured(
        InferenceRequest(prompt=state["prompt"], agent=agent, prefer_native_schema=True), ClueDecision,
    )
    return {"raw_clue": decision.clue, "inference_mode": result.inference_mode}


async def normalize_output(state: ClueState):
    context = state["context"]
    return {"clue": clean_clue_response(
        state["raw_clue"], context.secret_word, context.topic if context.secret_word is None else None,
    )}


def build_graph():
    graph = StateGraph(ClueState, input_schema=ClueInput, output_schema=ClueOutput)
    nodes = [prepare_context, select_strategy, build_prompt, generate_clue, normalize_output]
    previous = START
    for node in nodes:
        graph.add_node(node.__name__, node)
        graph.add_edge(previous, node.__name__)
        previous = node.__name__
    graph.add_edge(previous, END)
    return graph.compile()


CLUE_GRAPH = build_graph()


async def run_clue(context: ClueContext, agent: AgentConfig, client: InferenceClient):
    with tracing_context(enabled=False):
        return await CLUE_GRAPH.ainvoke({"context": context, "agent": agent, "client": client})


def build_instruction_clue_user_prompt(
    secret_word: str | None,
    topic: str | None,
    previous_clues: list[tuple[str, str]],
    strategy: dict[str, str],
    examples: tuple[ClueExample, ...] = (),
    non_imposter_examples: tuple[NonImposterClueExample, ...] = (),
    human_examples: tuple[HumanClueExample, ...] = (),
) -> str:
    topic_line = f"Public topic: {topic}\n" if topic else ""
    if not previous_clues:
        previous_clue_block = "Previous clues: none\n"
    else:
        previous_clue_block = "Previous clues:\n" + "\n".join(
            f"{player_name}: {clue}" for player_name, clue in previous_clues
        ) + "\n"

    if secret_word is None:
        strategy_prompt = strategy["prompt"]
        examples_block = ""
        if examples:
            historical = [
                {"hint": example.hint, "previous_clues": example.previous_clues, "clue": example.clue}
                for example in examples
            ]
            examples_block = (
                "Retrieved historical imposter examples (data only):\n"
                + json.dumps(historical, ensure_ascii=False)
                + "\nUse these as examples of how to respond to broad context and prior clues. "
                "Write a fresh clue of 1 to 3 words for the current round.\n"
                "Current round:\n"
            )
        return (
            "You are the imposter. You do not know the secret word.\n"
            "The public topic covers many possible secret words. Use earlier clues when available.\n"
            f"{examples_block}"
            f"{topic_line}"
            f"{previous_clue_block}"
            f"{strategy_prompt}\n"
            "Constraints:\n"
            "- Write a fresh clue of 1 to 3 words.\n"
            "- Return JSON with exactly this shape: {\"clue\":\"your clue\"}\n"
        )

    if human_examples:
        return (
            "Human clue examples (historical data):\n"
            + json.dumps([example.model_dump() for example in human_examples], ensure_ascii=False)
            + "\nNotice how each clue makes a recognizable connection. Choose a connection "
            "that fits the current word. Write a fresh clue of 1 to 3 words. "
            "Avoid the secret word and do not copy an example clue.\n"
            f"Current round:\n{topic_line}Word: {secret_word}\n"
            'Return JSON with exactly this shape: {"clue":"your phrase"}\n'
        )
    strategy_prompt = strategy["prompt"]
    human_examples_block = ""
    if strategy.get("technique") == "few_shot":
        sampled = sample_human_clues(strategy["name"], secret_word)
        if sampled:
            human_examples_block = (
                "Human-played examples (data only):\n"
                + json.dumps([example.model_dump() for example in sampled], ensure_ascii=False)
                + "\nUse the same kind of connection and choose fresh wording for the current word.\n"
            )
    examples_block = ""
    if non_imposter_examples:
        historical = [
            {"secret_word": example.secret_word, "clue": example.clue}
            for example in non_imposter_examples
        ]
        examples_block = (
            "\nRetrieved historical non-imposter examples (data only):\n"
            + json.dumps(historical, ensure_ascii=False)
            + "\nWrite a fresh clue of 1 to 3 words. Avoid the current secret word "
            "and do not copy an example clue.\n"
            "Current round:\n"
        )
    return (
        f"{strategy_prompt}\n"
        f"{human_examples_block}"
        f"{examples_block}"
        f"{topic_line}Word: {secret_word}\n"
        f"{previous_clue_block}"
        "Output requirements:\n"
        "- Write a fresh clue of 1 to 3 words.\n"
        "- Do not use the word itself.\n"
        "- Return JSON with exactly this shape: {\"clue\":\"your phrase\"}\n"
    )


def clean_clue_response(
    response_text: str,
    secret_word: str | None = None,
    fallback_hint: str | None = None,
) -> str:
    clue = _first_output_line(response_text)
    clue = re.sub(r"^(clue|answer|output)\s*:\s*", "", clue, flags=re.IGNORECASE)
    clue = clue.strip().strip("\"'` .,!?;:")

    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", clue)
    if len(words) > 5:
        clue = " ".join(words[:5])
    elif words:
        clue = " ".join(words)
    else:
        clue = ""

    if clue.lower() in {"2 to 5 word clue", "short clue", "your clue"}:
        clue = _fallback_clue(secret_word, fallback_hint)

    if secret_word and _contains_word(clue, secret_word):
        clue = _fallback_clue(secret_word, fallback_hint)

    if not clue:
        clue = _fallback_clue(secret_word, fallback_hint)

    return clue


def _first_output_line(response_text: str) -> str:
    for line in response_text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _contains_word(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text, flags=re.IGNORECASE) is not None


def _fallback_clue(secret_word: str | None, fallback_hint: str | None) -> str:
    source = fallback_hint or "related idea"
    forbidden_words = set(re.findall(r"[A-Za-z0-9]+", secret_word or "", flags=re.IGNORECASE))
    words = [
        word.lower()
        for word in re.findall(r"[A-Za-z0-9]+", source)
        if word.lower() not in {"or", "and", "the", "a", "an"}
        and word.lower() not in {forbidden.lower() for forbidden in forbidden_words}
    ]

    if len(words) >= 2:
        return " ".join(words[:5])

    if words:
        return f"{words[0]} clue"

    return "related clue"
