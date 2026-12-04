"""Label the Cultural Codes bank offline from the recorded human rationales."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

from prepare_human_clues import ROOT, load_cases, load_human_examples, normalized

DEFAULT_CASES = ROOT / "experiments/datasets/standard_benchmark.json"

# These examples were checked against the original target, clue, and rationale.
# Their short explanations document why these reference examples were selected.
REVIEWED = {
    "Indirect association": {
        ("time", "clock"): "A clock measures time.",
        ("luck", "wishbone"): "Breaking a wishbone is a good-luck tradition.",
        ("spell", "alphabet"): "The alphabet supplies the letters used to spell.",
    },
    "Side effect": {
        ("mine", "explosion"): "A mine can explode when triggered.",
        ("comic", "laugh"): "A comic can make the audience laugh.",
        ("cold", "freeze"): "Cold can make food freeze.",
    },
    "Context scene": {
        ("field", "corn"): "Corn evokes a field where crops grow.",
        ("tag", "playground"): "A playground is a common place to play tag.",
        ("opera", "theater"): "A theater is a common setting for opera.",
    },
    "Hidden detail": {
        ("angel", "halo"): "A halo is a recognizable visual detail in depictions of angels.",
        ("centaur", "horse"): "A centaur has the lower body of a horse.",
        ("king", "crown"): "A crown is a distinctive piece of a king's regalia.",
    },
    "Contrast hint": {
        ("row", "column"): "A column is the vertical counterpart of a row in a table.",
        ("pass", "fail"): "Fail is the opposite outcome from pass.",
        ("war", "peace"): "Peace contrasts with a state of war.",
    },
    "Specification": {
        ("state", "florida"): "Florida is a specific US state.",
        ("ghost", "casper"): "Casper is a specific fictional ghost.",
        ("ray", "manta"): "A manta is a specific kind of ray.",
    },
}
REVIEWED_BY_PAIR = {
    pair: (strategy, reason)
    for strategy, examples in REVIEWED.items()
    for pair, reason in examples.items()
}

# T and C stand for literal mentions of the target and clue in the rationale.
# Keep causal and subtype rules directional. A cause of the target, for example,
# does not demonstrate the game's Side effect strategy.
ARTICLE = r"(?:(?:a|an|the) )?"
RULES = {
    "Contrast hint": (
        r"[TC] (?:is|are|means) (?:the )?(?:opposite|counterpart) (?:of|to) " + ARTICLE + r"[TC]",
        r"[TC] contrasts? with " + ARTICLE + r"[TC]",
    ),
    "Side effect": (
        r"T (?:can )?(?:causes?|produces?|creates?|emits?|makes?|gives?|leads? to|results? in|enables?) "
        + ARTICLE + r"C",
        r"C (?:is |are )?(?:caused|produced|created|enabled) by " + ARTICLE + r"T",
        r"C (?:is|are) (?:a |the )?(?:result|effect|outcome) of " + ARTICLE + r"T",
    ),
    "Context scene": (
        r"T (?:(?:is|are|can be) )?(?:found|located|played|performed|seen|used|set) "
        r"(?:in|at|on) " + ARTICLE + r"C",
        r"C (?:(?:is|are|can be) )?(?:found|located|used|played|grows?) (?:in|at|on) " + ARTICLE + r"T",
        r"T (?:happens?|occurs?|lives?|appears?) (?:in|at|on) " + ARTICLE + r"C",
    ),
    "Hidden detail": (
        r"T (?:has|have|contains?|includes?|features?|wears?) " + ARTICLE + r"C",
        r"C (?:is|are) (?:a |the )?(?:small |distinctive )?(?:part|feature|detail|component) of "
        + ARTICLE + r"T",
        r"T (?:is|are) (?:made|composed) of " + ARTICLE + r"C",
    ),
    "Specification": (
        r"C (?:is|are) (?:a |an |the )?(?:kind|type|form|example|species|brand) of " + ARTICLE + r"T",
        r"^C (?:is|are) (?:a |an |the )(?:(?:famous|specific|fictional) )?T[.!]?$",
    ),
    "Indirect association": (
        r"[TC] (?:is |are )?(?:associated|related|connected|linked) (?:with|to) " + ARTICLE + r"[TC]",
        r"C (?:measures?|represents?|symboli[sz]es?|stands? for) " + ARTICLE + r"T",
        r"C (?:is |are )?used (?:to|for) " + ARTICLE + r"T",
        r"[TC] reminds? (?:me |you |people )?of " + ARTICLE + r"[TC]",
    ),
}
COMPILED_RULES = {
    strategy: tuple(re.compile(r"\b" + pattern + r"\b" if not pattern.startswith("^") else pattern)
                    for pattern in patterns)
    for strategy, patterns in RULES.items()
}
EQUIVALENCE = re.compile(
    r"\b(?:same (?:as|meaning)|synonyms?|another (?:name|word) for|also known as|equivalent to)\b"
    r"|^(?:T|C) (?:is|are|means?) (?:T|C)[.!]?$"
)


def classify(row):
    target, clue, rationale = (normalized(row[field]) for field in ("target", "clue", "rationale"))
    pair = (target, clue)
    if pair in REVIEWED_BY_PAIR:
        return REVIEWED_BY_PAIR[pair]
    if re.search(rf"\b{re.escape(target)}\b", clue):
        return "unclassified", "Clue repeats the target."

    by_term = {target: "T", clue: "C"}
    terms = "|".join(re.escape(term) for term in sorted(by_term, key=len, reverse=True))
    relation = re.sub(
        rf"(?<!\w)({terms})(?:es|s)?(?!\w)",
        lambda match: by_term[match[1]],
        rationale,
    )
    if EQUIVALENCE.search(relation):
        return "unclassified", "Rationale describes an equivalent or a direct definition."
    if "T" not in relation or "C" not in relation:
        return "unclassified", "Rationale does not explicitly name both terms."

    matches = [
        strategy for strategy, patterns in COMPILED_RULES.items()
        if any(pattern.search(relation) for pattern in patterns)
    ]
    if len(matches) == 1:
        return matches[0], f"Rationale matches the {matches[0]} relationship."
    if matches:
        return "unclassified", f"Rationale fits multiple strategies: {', '.join(matches)}."
    return "unclassified", "Rationale does not establish a supported relationship clearly."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rationales", required=True, type=Path)
    parser.add_argument("--correct-guesses", required=True, type=Path)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend-output", type=Path, help="Also export the labeled prompt bank as JSON.")
    args = parser.parse_args()

    held_out = {normalized(case.secret_word) for case in load_cases(args.cases)}
    examples = load_human_examples(args.rationales, args.correct_guesses, held_out)
    bank = {(normalized(row["target"]), normalized(row["clue"])) for row in examples}
    if missing := REVIEWED_BY_PAIR.keys() - bank:
        raise ValueError(f"Reviewed examples missing from the eligible source: {sorted(missing)}")

    counts = Counter()
    prompt_bank = defaultdict(list)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "target", "clue", "rationale", "strategy", "classification_reason", "selected_for_prompt",
        ))
        writer.writeheader()
        for row in examples:
            strategy, reason = classify(row)
            pair = (normalized(row["target"]), normalized(row["clue"]))
            writer.writerow({**row, "strategy": strategy, "classification_reason": reason,
                             "selected_for_prompt": "yes" if pair in REVIEWED_BY_PAIR else "no"})
            counts[strategy] += 1
            if strategy != "unclassified":
                prompt_bank[strategy].append(row)
    if args.backend_output:
        args.backend_output.parent.mkdir(parents=True, exist_ok=True)
        with args.backend_output.open("x", encoding="utf-8") as stream:
            json.dump(prompt_bank, stream, indent=2, ensure_ascii=False, sort_keys=True)
            stream.write("\n")
    print(f"Wrote {sum(counts.values())} records to {args.output}.")
    for strategy, count in sorted(counts.items()):
        print(f"{strategy}: {count}")


if __name__ == "__main__":
    main()
