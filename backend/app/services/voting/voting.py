import asyncio
from collections import Counter
from typing import Any

from app.services import latency
from app.services.agents.inference import (
    AgentConfig, InferenceClient, InferenceRequest, InferenceServiceError,
)
from app.services.agents.discussion import DiscussionVote, discussion_agent, player_context
from app.services.voting.probabilities import (
    PROBABILITY_INSTRUCTIONS, CachedBallot, pick_probability_target as _pick_probability_target,
    probability_ballot_model as _probability_ballot_model, validate_probabilities as _validate_probabilities,
)
from app.services.voting.schemas import AgentVoteResponse, VoteCountResponse, VoteResponse


VOTE_INSTRUCTIONS = (
    "Discussion has ended. Vote for one other participant. "
    "If your role is player, compare the other players' original clues against "
    "your_word and check whether their explanations consistently support those clues. "
    "A clue that fits the public topic could come from either role. A subtle clue "
    "can still be strong if it has a specific connection to your word. Use the "
    "speaking order and message sequence to distinguish clues and explanations "
    "given before an answer was mentioned from later agreement. Naming or repeating "
    "an answer after it became public is not evidence that a player knew it. "
    "Vote for the player with the weakest evidence that they knew the word when "
    "they gave their clue. If your role is imposter, vote for a plausible alternative "
    "suspect to avoid being eliminated. "
)

async def submit_round_vote(
    round_state: Any,
    agents: list[AgentConfig],
    voted_agent: AgentConfig | None,
    settings: Any,
    *, http_client=None,
) -> VoteResponse:
    agent_votes = await _build_agent_votes(
        round_state,
        agents,
        settings,
        http_client=http_client,
    )
    vote_counts, group_voted_player_id = _tally_round_votes(
        voted_agent.id if voted_agent is not None else None,
        agent_votes,
        round_state.player_names_by_id,
    )

    player_names_by_id = round_state.player_names_by_id
    imposter_was = player_names_by_id[round_state.imposter_player_id]
    group_voted_player_name = (
        player_names_by_id.get(group_voted_player_id)
        if group_voted_player_id is not None
        else None
    )
    imposter_won = group_voted_player_id != round_state.imposter_player_id

    return VoteResponse(
        voted_agent_id=voted_agent.id if voted_agent is not None else None,
        voted_agent_name=player_names_by_id[voted_agent.id] if voted_agent is not None else None,
        secret_word=round_state.secret_word,
        imposter_was=imposter_was,
        agent_votes=agent_votes,
        vote_counts=vote_counts,
        group_voted_player_id=group_voted_player_id,
        group_voted_player_name=group_voted_player_name,
        imposter_won=imposter_won,
        round_winner="imposter" if imposter_won else "players",
    )


def _tally_round_votes(
    human_voted_agent_id: str | None,
    agent_votes: list[AgentVoteResponse],
    player_names_by_id: dict[str, str],
) -> tuple[list[VoteCountResponse], str | None]:
    vote_counter: Counter[str] = Counter()
    if human_voted_agent_id is not None:
        vote_counter[human_voted_agent_id] += 1

    for agent_vote in agent_votes:
        target_id = agent_vote.voted_for if agent_vote.voted_for in player_names_by_id else None
        if target_id is not None:
            vote_counter[target_id] += 1

    if not vote_counter:
        return [], None

    highest_vote_total = max(vote_counter.values())
    leading_player_ids = [
        player_id
        for player_id, vote_total in vote_counter.items()
        if vote_total == highest_vote_total
    ]
    group_voted_player_id = leading_player_ids[0] if len(leading_player_ids) == 1 else None

    vote_counts = [
        VoteCountResponse(
            player_id=player_id,
            player_name=player_names_by_id.get(player_id, player_id),
            votes=vote_total,
        )
        for player_id, vote_total in sorted(
            vote_counter.items(),
            key=lambda item: (-item[1], player_names_by_id.get(item[0], item[0])),
        )
    ]

    return vote_counts, group_voted_player_id


async def _build_agent_votes(state, agents, settings, *, http_client=None):
    probability_vote = settings.vote_probabilities_enabled
    cache = getattr(state.discussion, "_vote_ballots", {})
    collection = getattr(state.discussion, "_vote_collection", None)
    votes = collection.ready if collection is not None else {}
    sequence = len(state.discussion.messages)
    cached = {agent.id: cache[agent.id] for agent in agents if probability_vote and agent.id in cache}
    missing = [agent for agent in agents if agent.id not in cached and agent.id not in votes]
    if probability_vote:
        latency.emit("vote_ballot_cache", round_id=state.id, phase="voting",
                     cached_ballots=len(cached), missing_ballots=len(missing))

    def build_vote(agent, target_id, inference_mode):
        return AgentVoteResponse(
            voter_agent_id=agent.id, voter_agent_name=state.player_names_by_id[agent.id],
            voted_for=target_id, inference_mode=inference_mode,
        )

    for agent in agents:
        if agent.id not in votes and (ballot := cached.get(agent.id)):
            latency.emit("vote_ballot_reused", round_id=state.id, phase="voting", agent_id=agent.id,
                         ballot_age_messages=max(0, sequence - ballot.processed_through))
            target = _pick_probability_target(ballot.scores, state.id, agent.id)
            votes[agent.id] = build_vote(agent, target, ballot.inference_mode)
    if not missing:
        return [votes[agent.id] for agent in agents]

    client = InferenceClient(settings, http_client=http_client)

    async def vote(agent):
        with latency.span("agent_vote", round_id=state.id, phase="voting",
                          agent_id=agent.id, turn_id=f"vote:{agent.id}"):
            eligible = tuple(player_id for player_id in state.playing_order if player_id != agent.id)

            def validate_target(result):
                if result.target_id not in eligible:
                    raise ValueError("Vote must target another participant")

            if probability_vote:
                if not eligible:
                    raise ValueError("A probability ballot requires another participant")
                model = _probability_ballot_model(eligible)
                validate = _validate_probabilities
                output_instructions = (
                    "Return only the ballot. " + PROBABILITY_INSTRUCTIONS
                    + "Your highest score will be your vote. "
                )
            else:
                model = DiscussionVote
                validate = validate_target
                output_instructions = "Return only target_id. "
            decision, result = await client.generate_structured(InferenceRequest(
                agent=discussion_agent(agent),
                prompt=VOTE_INSTRUCTIONS + output_instructions + "GAME_CONTEXT:\n" + player_context(state, agent.id),
                prefer_native_schema=probability_vote,
            ), model, validate=validate)
            if probability_vote:
                scores = decision.probabilities.model_dump(by_alias=True)
                cache[agent.id] = CachedBallot(scores, sequence, result.inference_mode)
                target_id = _pick_probability_target(scores, state.id, agent.id)
            else:
                target_id = decision.target_id
            votes[agent.id] = build_vote(agent, target_id, result.inference_mode)

    # Await every task before closing the shared HTTP client, including on failure.
    results = await asyncio.gather(*(vote(agent) for agent in missing), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise InferenceServiceError("Discussion-aware voting failed; please retry") from result
    return [votes[agent.id] for agent in agents]
