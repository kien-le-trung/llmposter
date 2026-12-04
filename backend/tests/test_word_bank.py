import json
from collections import Counter

from app.services.word_bank import WORD_BANK_PATH, list_word_bank_entries, normalize_topic, select_random_word


def test_committed_word_bank_has_expected_shape() -> None:
    raw_entries = json.loads(WORD_BANK_PATH.read_text(encoding="utf-8"))
    entries = list_word_bank_entries()
    words = [entry.word for entry in entries]

    assert 0 < len(entries) < 500
    assert min(Counter(entry.topic for entry in entries).values()) >= 6
    assert all(set(entry) == {"word", "topic"} for entry in raw_entries)
    assert len(set(words)) == len(words)
    assert all(entry.word for entry in entries)
    assert all(entry.topic for entry in entries)
    assert any(" " in entry.topic for entry in entries)
    assert all(entry.word != entry.topic for entry in entries)


def test_select_random_word_returns_word_and_topic() -> None:
    entries = list_word_bank_entries()

    word, topic = select_random_word(choice_func=lambda choices: choices[0])

    assert word == entries[0].word
    assert topic == entries[0].topic


def test_normalize_topic_keeps_all_words() -> None:
    assert normalize_topic("  Space   and astronomy  ") == "Space and astronomy"
    assert normalize_topic("   ") == ""
