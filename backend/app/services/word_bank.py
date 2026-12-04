import json
import random
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
WORD_BANK_PATH = DATA_DIR / "word_bank.json"


@dataclass(frozen=True)
class WordBankEntry:
    word: str
    topic: str


class WordBankError(Exception):
    """Raised when the committed word bank cannot be used."""


def select_random_word(
    choice_func: Callable[[Sequence[WordBankEntry]], WordBankEntry] = random.choice,
) -> tuple[str, str]:
    entries = list_word_bank_entries()
    if not entries:
        raise WordBankError("Word bank is empty")

    entry = choice_func(entries)
    return entry.word, entry.topic


def list_word_bank_entries() -> list[WordBankEntry]:
    return list(_load_word_bank_entries())


def normalize_topic(topic: str) -> str:
    return " ".join(topic.split())


def topic_mentions_word(topic: str, word: str) -> bool:
    normalized_word = normalize_topic(word).casefold()
    return bool(normalized_word and re.search(
        rf"(?<!\w){re.escape(normalized_word)}(?!\w)", normalize_topic(topic).casefold(),
    ))


def find_word_topic(word: str) -> str | None:
    key = " ".join(word.casefold().split())
    return next((entry.topic for entry in _load_word_bank_entries() if entry.word == key), None)


@lru_cache
def _load_word_bank_entries() -> tuple[WordBankEntry, ...]:
    try:
        raw_entries = json.loads(WORD_BANK_PATH.read_text(encoding="utf-8"))
    except OSError as exc:
        raise WordBankError(f"Could not read word bank: {WORD_BANK_PATH}") from exc
    except json.JSONDecodeError as exc:
        raise WordBankError(f"Word bank contains invalid JSON: {WORD_BANK_PATH}") from exc

    if not isinstance(raw_entries, list):
        raise WordBankError("Word bank must be a JSON list")

    entries = tuple(_parse_word_bank_entry(index, entry) for index, entry in enumerate(raw_entries))
    if not entries:
        raise WordBankError("Word bank is empty")

    if len({entry.word for entry in entries}) != len(entries):
        raise WordBankError("Word bank contains duplicate words")
    return entries


def _parse_word_bank_entry(index: int, entry: object) -> WordBankEntry:
    if not isinstance(entry, dict):
        raise WordBankError(f"Word bank entry {index} must be an object")

    word = entry.get("word")
    topic = entry.get("topic")
    if not isinstance(word, str) or not isinstance(topic, str):
        raise WordBankError(f"Word bank entry {index} must contain word and topic strings")

    normalized_word = " ".join(word.casefold().split())
    normalized_topic = normalize_topic(topic)
    if not normalized_word:
        raise WordBankError(f"Word bank entry {index} has an empty word")
    if not normalized_topic:
        raise WordBankError(f"Word bank entry {index} has an empty topic")
    if topic_mentions_word(normalized_topic, normalized_word):
        raise WordBankError(f"Word bank entry {index} reveals its word in its topic")

    return WordBankEntry(word=normalized_word, topic=normalized_topic)
