from app.services.agents.strategy_loader import (
    DEFAULT_PROMPT_TECHNIQUE,
    PROMPT_TECHNIQUES,
    load_strategy_group,
    normalize_prompt_technique,
)


def test_default_prompt_technique_is_few_shot() -> None:
    assert DEFAULT_PROMPT_TECHNIQUE == "few_shot"
    assert normalize_prompt_technique(None) == "few_shot"
    assert normalize_prompt_technique("unknown") == "few_shot"


def test_all_non_imposter_prompt_techniques_load() -> None:
    for technique in PROMPT_TECHNIQUES:
        strategies = load_strategy_group("non_imposter", technique)
        assert strategies
        assert all(strategy["name"] and strategy["prompt"] for strategy in strategies)


def test_all_imposter_prompt_techniques_load() -> None:
    for technique in PROMPT_TECHNIQUES:
        strategies = load_strategy_group("imposter", technique)
        assert strategies
        assert all(strategy["name"] and strategy["prompt"] for strategy in strategies)


def test_prompt_changes_across_techniques() -> None:
    prompts = {
        load_strategy_group("non_imposter", technique)[0]["prompt"]
        for technique in PROMPT_TECHNIQUES
    }
    assert len(prompts) == len(PROMPT_TECHNIQUES)


def test_strategy_groups_return_default_technique() -> None:
    for group in ("non_imposter", "imposter"):
        strategies = load_strategy_group(group)
        assert strategies
        assert all(strategy["technique"] == DEFAULT_PROMPT_TECHNIQUE for strategy in strategies)
