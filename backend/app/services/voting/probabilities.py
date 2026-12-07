"""Private probability ballots shared by debate and voting."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import fsum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, create_model


PROBABILITY_INSTRUCTIONS = (
    "Include a private probabilities object keyed by eligible player ID. Give one number from 0 to 1 "
    "per other player, excluding yourself. The scores must sum to 1. "
    "If you are a regular player, score the likelihood each other player is the imposter. "
    "If you are the imposter, score the plausibility of voting for each alternative suspect. "
    "Your highest score will be your vote. "
)
Probability = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]


@dataclass(frozen=True)
class CachedBallot:
    scores: dict[str, float]
    processed_through: int
    inference_mode: str


def unique_object(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("A probability ballot must not repeat a key")
    return fields


class ProbabilityBallot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @classmethod
    def model_validate_json(cls, json_data, **kwargs):
        json.loads(json_data, object_pairs_hook=unique_object)
        return super().model_validate_json(json_data, **kwargs)


def score_model(eligible):
    return create_model("PlayerProbabilities", __config__=ConfigDict(extra="forbid"), **{
        f"candidate_{index}": (Probability, Field(alias=player_id))
        for index, player_id in enumerate(eligible)
    })


def probability_ballot_model(eligible):
    return create_model("DiscussionVoteProbabilities", __base__=ProbabilityBallot,
                        probabilities=(score_model(eligible), ...))


def validate_scores(scores):
    if not 0.99 <= fsum(scores.model_dump().values()) <= 1.01:
        raise ValueError("Vote probabilities must sum to 1")


def validate_probabilities(ballot):
    validate_scores(ballot.probabilities)


def pick_probability_target(scores, round_id, voter_id):
    best = max(scores.values())
    tied = sorted(player_id for player_id, score in scores.items() if score == best)
    seed = sha256(json.dumps([round_id, voter_id]).encode()).digest()
    return tied[int.from_bytes(seed, "big") % len(tied)]
