"""Local app factory for the human clue comparison."""

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path


def create_app():
    database_url = os.environ["DATABASE_URL"]
    if not database_url.startswith("sqlite:///") or database_url.endswith(":memory:"):
        raise RuntimeError("The human clue experiment requires its own SQLite file.")

    import httpx
    from sqlalchemy import event
    from app.core.config import HumanClueExample, Settings
    from app.db.seed import init_database
    from app.db.session import engine
    from app.main import create_app as create_game

    config = json.loads(Path(os.environ["HUMAN_CLUE_RUN_CONFIG"]).read_text(encoding="utf-8"))
    if engine.url.drivername != "sqlite" or engine.url.database != config["database"]:
        raise RuntimeError("Experiment database differs from the isolated SQLite file.")
    settings = Settings(
        _env_file=None,
        llm_config=config["llm_config"],
        inference_mode="remote",
        agent_config_source="static",
        discussion_duration_seconds=config["discussion_seconds"],
        discussion_max_concurrent_turns=4,
        imposter_clue_rag_enabled=False,
        non_imposter_clue_rag_enabled=False,
    )
    settings._human_clue_examples = {
        word.casefold(): tuple(HumanClueExample.model_validate(row) for row in examples)
        for word, examples in config["examples_by_word"].items()
    }

    @event.listens_for(engine, "connect")
    def sqlite_now(connection, _record):
        from datetime import UTC, datetime

        connection.create_function("now", 0, lambda: datetime.now(UTC).isoformat(sep=" "))

    init_database()
    game = create_game(settings)
    lifespan = game.router.lifespan_context
    captures = set()
    prompt_dir = Path(config["prompt_dir"])

    async def capture_clue_prompt(request):
        prompt = json.loads(request.content)["messages"][-1]["content"]
        if len(captures) == 2 or '"title":"ClueDecision"' not in prompt:
            return
        role = "imposter" if "\nYou are the imposter." in prompt else "non_imposter"
        if role not in captures:
            (prompt_dir / f"{role}_smoke_prompt.txt").write_text(prompt, encoding="utf-8")
            captures.add(role)

    @asynccontextmanager
    async def experiment_lifespan(app):
        async with lifespan(app):
            client = app.state.inference_http_client
            client.timeout = httpx.Timeout(60)
            client.event_hooks["request"].append(capture_clue_prompt)
            yield

    game.router.lifespan_context = experiment_lifespan
    return game
