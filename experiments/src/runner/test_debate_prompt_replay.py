import json
from collections import Counter

from runner.run_debate_prompt_replay import MODEL, RUBRIC, cases, score


def test_replay_cases_balance_roles_and_hide_the_word_from_imposters():
    rows = list(cases())
    assert len({case[0] for case in rows}) == 24
    roles = Counter()
    for _, word, _, _, snapshot in rows:
        context = json.loads(snapshot.context_json)
        role = context["your_role"]
        roles[role] += 1
        assert context.get("your_word") == (word if role == "player" else None)
        for message in context["recent_messages"] + context["new_messages"]:
            if message["reply_to"]:
                sources = context["clues"] + context["recent_messages"] + context["new_messages"]
                source = next(row for row in sources if row["source_key"] == message["reply_to"])
                assert source["player_id"] == message["recipient_player_id"]
    assert roles == {"player": 12, "imposter": 12}


def test_scoring_rejects_candidate_with_invalid_output(tmp_path):
    rows, ratings = {}, {}
    for index in range(24):
        for arm in ("baseline", "candidate"):
            key = f"{index}-{arm}"
            rows[key] = dict(variant=arm, context={"your_role": "player" if index < 12 else "imposter"},
                             literal_disclosure=False, invalid=arm == "candidate" and index == 0)
            ratings[key] = dict.fromkeys(RUBRIC, False)
            ratings[key].update(useful=arm == "candidate", repeated=arm == "baseline")
    (tmp_path / "checkpoint.json").write_text(json.dumps(dict(model=MODEL, results=rows)))
    rating_file = tmp_path / "ratings.json"
    rating_file.write_text(json.dumps(ratings))
    score(tmp_path, rating_file)
    result = json.loads((tmp_path / "metrics.json").read_text())
    assert result["useful_change_points"] == 100
    assert not result["advance"]
