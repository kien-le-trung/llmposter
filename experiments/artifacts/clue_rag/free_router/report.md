# Clue RAG experiment

Scored 20 rounds in 10 matched pairs. OpenRouter HTTP attempts: 476.

- Regular: 73.6 → 76.0, +2.4 points (95% interval -2.9 to +7.8).
- Imposter: 69.2 → 75.0, +5.8 points (95% interval +1.2 to +11.7).
- All: 72.5 → 75.7, +3.2 points (95% interval -1.0 to +7.4).

The overall result is inconclusive.

Gameplay used OpenRouter's Free Models Router. The serving model could vary by request.

The retrieval corpus comes from completed local historical games. Evaluation words were held out. Judges rated regular and imposter clues in separate calls.

- Imposter survival: 50.0% → 50.0% (+0.0 percentage points).
- Regular vote accuracy: 66.7% → 53.3% (-13.3 percentage points).
- Rounds with debate: 40.0% → 70.0% (+30.0 percentage points).
- Duplicate clues: 0.0% → 0.0% (+0.0 percentage points).
- Raw disclosure: 0.0% → 0.0% (+0.0 percentage points).
- Final disclosure: 0.0% → 0.0% (+0.0 percentage points).
- Regular retrieval: 0.0% → 100.0% (+100.0 percentage points).
- Imposter retrieval: 0.0% → 100.0% (+100.0 percentage points).

Skipped 2 pair(s) after exhausting attempts:

- Pair 10: Judge nvidia/nemotron-3.5-lightning:free did not return one valid rating per clue for the regular role.
- Pair 11: Judge nvidia/nemotron-3.5-super-vl:free did not return one valid rating per clue for the regular role.
