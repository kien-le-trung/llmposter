import asyncio
from datetime import UTC, datetime
import json
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.db.models import DiscussionMessageModel, VoteModel
from app.services.agents import debate_episodes as episodes, episode_review


def annotation(ordinal=1, evidence=("discussion:1",)):
    return dict(ordinal=ordinal, situation_tag="direct_question", situation="A clue was questioned",
                assessment="Morgan already named Satellite", move="Distinguish two readings",
                decision_summary="Address the narrower question", evidence=list(evidence))


def make_job():
    context = dict(your_role="player", your_word="Satellite",
                   players=[{"id": "agent_a", "name": "Morgan"}], clues=[], recent_messages=[],
                   new_messages=[dict(player_id="agent_a", text="Satellite at morgan@example.com",
                                      source_key="discussion:1")],
                   memory={"summary": "Morgan guesses Satellite", "observations": [], "suspicions": [], "questions": []})
    snapshot = SimpleNamespace(context_json=json.dumps(context), round_id="round-1", agent_id="agent_a")
    comments = [SimpleNamespace(id=f"msg-{i}", text="Morgan mentioned Satellite", recipient_player_id=None,
                                reply_to=None) for i in (1, 2)]
    return episodes.make_job(snapshot, comments, "Satellite")


def test_annotation_uses_one_strict_request_and_persists_idempotently():
    job = make_job()
    assert not any(secret in job.prompt_data for secret in ("Satellite", "Morgan", "morgan@example.com"))
    attempts = []

    def respond(request):
        body = json.loads(request.content)
        attempts.append(body)
        assert body["model"] == episodes.MODEL
        assert body["provider"]["require_parameters"] is True
        native = body["response_format"]
        assert native["type"] == "json_schema" and native["json_schema"]["strict"] is True
        assert native["json_schema"]["schema"]["$defs"]["EpisodeAnnotation"]["additionalProperties"] is False
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps({"episodes": [annotation(2), annotation(1)]}),
        }}]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return await episodes.annotate(client, "fixture", job)

    captured = asyncio.run(run())
    assert len(attempts) == 1
    assert captured["msg-1"]["assessment"] == "[redacted] already named [redacted]"
    assert captured["msg-2"]["role"] == "regular"
    engine = create_engine("sqlite:///:memory:")
    DiscussionMessageModel.__table__.create(engine)
    sessions = sessionmaker(bind=engine)
    with sessions.begin() as db:
        db.add_all(DiscussionMessageModel(id=message_id, round_id="round-1", player_id="agent_a", player_name="Agent",
                  text="public", sequence=i, inference_mode="openrouter", created_at=datetime.now(UTC))
                   for i, message_id in enumerate(captured, 1))
    assert episodes.store_episodes(sessions, "wrong-round", captured) == 0
    assert episodes.store_episodes(sessions, "round-1", captured) == 2
    assert episodes.store_episodes(sessions, "round-1", captured) == 0
    with sessions() as db:
        assert db.scalar(select(DiscussionMessageModel.episode)) == captured["msg-1"]
    engine.dispose()


@pytest.mark.parametrize("invalid", [annotation(1), annotation(2, ("discussion:99",))])
def test_annotation_rejects_duplicate_ordinals_and_unseen_evidence(invalid):
    async def run():
        def respond(request):
            return httpx.Response(200, json={"choices": [{"message": {
                "content": json.dumps({"episodes": [annotation(1), invalid]}),
            }}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with pytest.raises(ValueError):
                await episodes.annotate(client, "fixture", make_job())

    asyncio.run(run())


def test_retrieval_filters_role_round_and_approval_and_hides_provenance(tmp_path):
    def card(message_id, round_id, *, role="regular", approved=True, move="Clarify distance"):
        return dict(approved=approved, source_round_id=round_id, source_message_id=message_id,
                    role=role, situation_tag="direct_question", situation="A question about distance",
                    assessment="Multiple readings", move=move, decision_summary="Clarify the intended reading")

    data = [card("1", "current"), card("2", "a"), card("3", "a"), card("4", "b", role="imposter"),
            card("5", "c", move="Compare two readings")]
    path = tmp_path / "reviewed.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    context = dict(your_role="player", your_id="agent_a", recent_messages=[],
                   new_messages=[{"recipient_player_id": "agent_a", "text": "How much distance?"}])
    result = episodes.select_examples(context, "current", episodes.load_corpus(path))
    assert [item["move"] for item in result] == ["Clarify distance", "Compare two readings"]
    assert set(result[0]) == {"situation", "assessment", "move", "decision_summary"}
    unreviewed = tmp_path / "unreviewed.json"
    unreviewed.write_text(json.dumps([card("6", "d", approved=False)]), encoding="utf-8")
    assert episodes.load_corpus(unreviewed) == ()


def test_review_export_and_coverage_ignore_incomplete_rounds(monkeypatch, tmp_path, capsys):
    engine = create_engine("sqlite:///:memory:")
    DiscussionMessageModel.__table__.create(engine)
    VoteModel.__table__.create(engine)
    sessions = sessionmaker(bind=engine)
    monkeypatch.setattr(episode_review, "SessionLocal", sessions)
    saved = {key: value for key, value in annotation().items() if key != "ordinal"}
    saved.update(role="regular", schema_version=1)
    with sessions.begin() as db:
        db.add(VoteModel(id="vote", round_id="complete", voter_id="group", voter_name="Group", imposter_won=True))
        for index, (round_id, player_id, value) in enumerate([
            ("complete", "agent_a", saved), ("complete", "agent_b", None), ("complete", "human", None),
            ("incomplete", "agent_a", saved),
        ], 1):
            db.add(DiscussionMessageModel(id=f"msg-{index}", round_id=round_id, player_id=player_id,
                                         player_name="Player", text="public", sequence=index,
                                         inference_mode="openrouter", created_at=datetime.now(UTC), episode=value))
    episode_review.coverage(None)
    assert json.loads(capsys.readouterr().out) == {"eligible_comments": 2, "annotated_comments": 1, "coverage": 0.5}
    output = tmp_path / "candidates.json"
    episode_review.export(output, 100, None)
    exported, = json.loads(output.read_text(encoding="utf-8"))
    assert exported["approved"] is False and exported["source_message_id"] == "msg-1"
    assert "evidence" not in exported
    engine.dispose()
