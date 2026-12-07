# Experiments

This folder stores benchmark datasets, component configs, composed run configs,
and experiment runners.

## Layout

- `artifacts/backend/`: retained backend diagnostic runs, latency pilots, test outputs, and tool caches.
- `artifacts/root/`: pytest temporary folders and tool caches moved from the repository root.
- `datasets/`: fixed benchmark datasets.
- `run_configs/`: full run configs and component configs.
- `run_configs/llm_configs/`: LLM provider/model components.
- `run_configs/embedding_configs/`: embedding model components.
- `run_configs/eval_dataset_configs/`: dataset selection components.
- `run_configs/prompt_configs/`: prompt technique components.
- `run_configs/voting_algo_configs/`: voting algorithm components.
- `src/runners/`: experiment runner and config composition scripts.

## Offline model training

From the repository root, install the training dependencies with
`python -m pip install -e "./backend[training]"`. Use `./backend[dev,training]`
if you also need the experiment runner and MLflow dependencies.

## Runners

Start the backend with a run config:

```powershell
python experiments/src/runners/run_backend.py --config qwen_7b
```

Compose a run config from components:

```powershell
python experiments/src/runners/compose_run_config.py --llm qwen_7b --embedding nomic_embed_text --prompt few_shot --eval-dataset standard_benchmark --voting-algo llm
```

Live rounds always include timed discussion and structured LLM voting, including
AI-only rounds (`include_human: false`). Clues use the backend's LangGraph pipeline.
The runner waits for discussion to close before explicitly requesting votes.
Its default polling timeout is 180 seconds; use a longer timeout when configuring
longer discussions or slower inference. Embedding components remain available for
offline workflows and do not select the live voting algorithm.

## Human examples versus the current clue strategy

Start Qwen3-32B on HPC and open your SSH tunnel separately. The experiment
accepts the loopback URL of that existing tunnel. It starts its own local game
backends with separate SQLite databases and uses the same served model for clues,
discussion, votes, and the post-game secret-word guesser.

The two [Cultural Codes source files](https://github.com/SALT-NLP/codenames/tree/main/data)
are stored locally under `experiments/artifacts/human_clues/source/`. To populate
that directory on a fresh checkout, run these commands from the repo root.

```powershell
$sourceDir = "experiments/artifacts/human_clues/source"
$culturalCodes = "https://raw.githubusercontent.com/SALT-NLP/codenames/main/data"
New-Item -ItemType Directory -Force $sourceDir | Out-Null
Invoke-WebRequest -UseBasicParsing "$culturalCodes/target_rationale_task/all.csv" -OutFile "$sourceDir/target_rationales.csv"
Invoke-WebRequest -UseBasicParsing "$culturalCodes/correct_guess_task/all.csv" -OutFile "$sourceDir/correct_guesses.csv"
```

Put the Gemini key in the named `GEMINI_API_KEY` process
environment field for preparation. Preparation selects successfully understood
single-target clues, embeds target words, and freezes three examples per
evaluation word. Review the resulting matches and similarity scores before the
run. The model games use the frozen JSON and do not call Gemini.

```powershell
python experiments/src/runner/prepare_human_clues.py --rationales experiments/artifacts/human_clues/source/target_rationales.csv --correct-guesses experiments/artifacts/human_clues/source/correct_guesses.csv --output experiments/artifacts/human_clues/examples.json
python experiments/src/runner/run_human_clues.py --vllm-url http://127.0.0.1:8000 --examples experiments/artifacts/human_clues/examples.json --output experiments/artifacts/human_clues/pilot
```

Use the local port you forwarded. Provide `--model` for a server advertising
several model IDs or `--api-key-env HPC_VLLM_API_KEY` if the server requires
authentication. The default is five word/hint pairs, three repetitions and 30
seconds of discussion. Both excluded smoke games run before the 30 measured
games and print their outgoing non-imposter prompts. Use `--smoke-only` for the
two-game check and choose a new output directory for the measured run.

The output includes the frozen input and settings in `params.json`, per-arm smoke
prompts and backend logs, `games.jsonl`, `metrics.json`, and `blind_ratings.csv`.
Have raters fill in preferences as `a`, `b`, or `tie`, and mark recognizability
separately. Keep `rating_key.json` out of the rating packet and use it to decode
the results. Use this pilot to compare the two complete prompts.

## OpenRouter human-clue experiment with immediate voting

The default run compares zero-shot clues with three human examples sampled from
the assigned strategy. It uses GLM-5.3 on OpenRouter, with ten matched cases for
20 measured games. A separate case runs once per condition as a smoke check.
The four AIs vote immediately after the clues. Each smoke game must produce
four valid votes and a usable secret guess before measured games start.

```powershell
& .\backend\venv\Scripts\python.exe experiments/src/runner/run_human_clues_openrouter.py `
  --model z-ai/glm-5.3 --output experiments/artifacts/human_clues/glm53_few_vs_zero `
  --trace-requests
```

GLM-5.3 is a paid model. The run makes 198 requests without retries, capped at
330 attempts. It uses the backend's classified human clue bank and reports
matched clue-only win rates, secret-word leakage, clue length, repeated clues,
and reported cost. Human naturalness and recognizability ratings are exported
for blind review. Use `--smoke-only` with a separate output directory to check
the two prompts and the output schemas by themselves.

### Earlier free-router comparison

With `--model openrouter/free`, the runner uses all 30 word/hint pairs in `standard_benchmark.json` and two
conditions, for 60 measured games plus two smoke games. Each matched pair
shares a roster, imposter, and speaking order. The four AIs vote immediately
after the clues. The reported non-imposter win rate measures clue-only play.
The experiment runs locally without starting the game server or a database.

Prepare the examples from the Cultural Codes files described above. Set
`GEMINI_API_KEY` for preparation and `OPENROUTER_API_KEY` for the experiment.
The runner uses OpenRouter's `openrouter/free` auto-router. OpenRouter selects a
compatible free model per request; the actual routed model is recorded with
each HTTP attempt in `games.jsonl` and the checkpoint.

```powershell
$python = ".\backend\venv\Scripts\python.exe"
& $python experiments/src/runner/prepare_human_clues.py `
  --rationales experiments/artifacts/human_clues/source/target_rationales.csv `
  --correct-guesses experiments/artifacts/human_clues/source/correct_guesses.csv `
  --cases experiments/datasets/standard_benchmark.json `
  --output experiments/artifacts/human_clues/examples_full.json

& $python experiments/src/runner/run_human_clues_openrouter.py `
  --model "openrouter/free" `
  --examples experiments/artifacts/human_clues/examples_full.json `
  --output experiments/artifacts/human_clues/openrouter_full
```

The free-router run uses 556 inference requests without retries and caps at 928
including smoke tests and retries. It checks the remaining account quota before
each pair, leaves 50 requests in reserve, and spaces requests at least 4.1
seconds apart. Run a single experiment at a time on the shared free allowance.
If the runner pauses for quota, rerun the same command with `--resume` and the
same output directory after the UTC reset. A game interrupted before voting
completed is recorded as failed and its requests remain counted.
`--smoke-only` with a separate output directory runs just the two prompt and vote
checks. Those requests also count against your live allowance.

Add `--verbose` for game and phase progress or `--trace-requests` for progress
plus HTTP attempts, status codes, and retry delays. When OpenRouter supplies a
rate-limit source, the runner prints it with the trace and saves it in the
request record. Request traces and attempt records also include the actual model
OpenRouter routed to when the response identifies it. Since auto-routing can
select a different free model between requests, results compare the prompt
conditions under the router's model pool rather than under one fixed model. If
smoke fails, the runner reports the phase and preserves the
attempts and any captured clue prompts. Use a new output directory for a fresh
smoke run.

`games.jsonl` contains clues, votes, guesses, failures, and HTTP attempts.
`metrics.json` reports the win rates and matched comparison. Once the sweep
finishes, share `blind_ratings.csv` with reviewers and keep `rating_key.json`
separate. The OpenRouter runner stores its progress in `checkpoint.json`.

## Paired clue-RAG experiment

For the paired clue-RAG experiment, run the following from the repository root.
Gameplay uses `openrouter/free`, and the serving model is recorded for each request.
The two configured judges score every completed pair. Use a fresh output directory
for the routed run if you have a checkpoint from the earlier pinned-model experiment.
Reuse the routed run's directory to resume. It contains the frozen archive, SQLite
store, manifest, blinded ratings, metrics, and report. If a pair exhausts its
gameplay or judging attempts, the runner records the failure and continues with
the next pair. Only completed pairs contribute to scores. A later invocation
retries incomplete pairs and reuses their successful games and ratings.

```powershell
& .\backend\venv\Scripts\python.exe experiments/src/runner/run_clue_rag.py `
  --output experiments/artifacts/clue_rag/free_router --wait-for-quota --progress
```

`--progress` prints the current gameplay arm or judging stage, scored and skipped
pairs, and OpenRouter request attempts. Run `--progress-only` with the same output
directory from another terminal to read the latest saved status without starting inference.

Use `--dry-run` with a separate directory to exercise the pipeline with fixture
models, or `--report-only` to regenerate the report from a saved checkpoint.

## Free-debate prompt replay

Run the original baseline and the sectioned live prompt on the same 24 synthetic
snapshots. The runner saves each turn and resumes using the same output directory
for the same prompt pair.

```powershell
& .\backend\venv\Scripts\python.exe experiments/src/runner/run_debate_prompt_replay.py `
  --output experiments/artifacts/debate_prompt_replay/run
```

Review `blind.json` before opening the checkpoint. For each blind ID, record
boolean `useful`, `answered`, `repeated`, `invented`, and `disclosed` values in a
JSON object keyed by those IDs. Mark silence useful only where it serves the
case's stated expectation. Judge whether the turn directly answers a question,
repeats a point without new evidence, states unsupported facts as established,
or reveals the secret word in public. Use `--ratings <file>` with the same
`--output` to calculate the paired comparison and promotion decision.

## Free-debate history retrieval replay

This offline experiment compares the backend's eight-message recency window with
three recent messages and up to five retrieved older messages. Both arms use the
same recorded turns, private memory, live prompt, and model. The frozen anonymized
rounds and annotated cases are in `artifacts/debate_history_replay/20261206` under
`experiments`.

```powershell
& .\backend\venv\Scripts\python.exe experiments/src/runner/run_debate_history_replay.py `
  --output experiments/artifacts/debate_history_replay/20261206
```

`blind.json` contains the review packet. Use `--ratings <file>` with the same
output directory to score matched turns. The rating fields are `useful`,
`answered`, `repeated`, `invented`, `disclosed`, and `grounded`.
Count a direct answer as useful when it clarifies the question safely, even if it
restates an earlier explanation. Count a repeated question when it reopens a
resolved point without narrowing it. Mark a published turn grounded when its
claims and reply targets are supported by the recorded prefix. Silence can be
useful when the exchange is resolved and adds no grounding claim.

## Debate episodic memory

Set `OPENROUTER_STRICT_GAMEPLAY_SCHEMA_ENABLED=true` on a verified OpenRouter
route to send native strict JSON Schema for debate comments and clues. Voting
retains its existing structured prompt. Keep this option off for experiment
transports that parse the schema appended to the prompt.

Episodic memory settings default to off. Apply the `0007_discussion_episodes`
migration before enabling capture. From `backend`, smoke-test the strict GLM-5.3
schema with `venv/Scripts/python.exe -m app.services.agents.episode_review --smoke`.
The smoke sends one synthetic OpenRouter request. Then set
`DEBATE_EPISODE_CAPTURE_ENABLED=true` to annotate published agent comments in the
background. A completed debate can still have comments with missing annotations.

Export reviewed-corpus candidates from `backend` with
`venv/Scripts/python.exe -m app.services.agents.episode_review --export candidates.json`.
Use `--coverage --since <ISO-8601 time>` to measure coverage from the date capture
was enabled.
Compare each candidate against its recorded exchange. In a separate reviewed JSON
file, retain only faithful, useful, anonymized cards and set their `approved` field
to `true`. Remove names, candidate answers, and details that identify the historical
round from the descriptive fields. Keep the role, situation tag, and internal
source IDs for filtering. The server loads the reviewed file on first use and
caches it until restart.

From the repository root, run the matched pilot with the approved corpus. This
explicit option uses paid GLM-5.3 in both arms, with a cap of 100 HTTP attempts.

```powershell
& .\backend\venv\Scripts\python.exe experiments/src/runner/run_debate_history_replay.py `
  --source experiments/artifacts/debate_history_replay/20261206 `
  --output experiments/artifacts/debate_episode_replay/run `
  --episode-corpus path/to/reviewed-episodes.json
```

Review the anonymized `blind.json` and use `--ratings <file>` to score matched
turns. Check episode exposure, usefulness, repeated questions, unsupported claims,
and disclosures. Report annotation coverage and faithfulness from the corpus audit.
Replay p95 graph time is an inference measure. For live time to publish, compare
the existing discussion turn timing using the same concurrency and model.
After reviewing the pilot, set `DEBATE_EPISODE_CORPUS_PATH` to the reviewed file and
`DEBATE_EPISODE_RETRIEVAL_ENABLED=true` to serve approved examples in live debate.

## Probability ballot replay

`VOTE_PROBABILITIES_ENABLED=true` collects a private probability ballot with each
debate response, including silent turns. Voting uses the latest valid ballot and
requests only missing ones. Each agent still casts one vote for the player it
scored highest. Enable `OPENROUTER_STRICT_GAMEPLAY_SCHEMA_ENABLED=true` to use
native schema enforcement on a supported OpenRouter route.

Compare the formats on the previously anonymized completed debates using the
configured OpenRouter model. This replay omits the human ballot in both arms,
preserves the transcript, and can use paid inference. It has a 60-request cap.

```powershell
& .\backend\venv\Scripts\python.exe experiments/src/runner/run_vote_probability_replay.py `
  --source experiments/artifacts/debate_history_replay/20261206/rounds.json `
  --output experiments/artifacts/vote_probability_replay/run
```

The checkpoint records model ballots and per-request timings. The metrics report
regular-player accuracy, group outcomes, retries, and vote latency for matched rounds.
Use `--compare-cached` with a fresh output directory to compare generating ballots
during the final recorded debate batch with generating them after voting starts.
This comparison keeps the recorded transcript fixed and reports completed debate
responses, ballot coverage, and inference calls on the vote path.

## Public-topic debate smoke run

Run the ten-case fairness pilot from the repository root:

```powershell
& .\backend\venv\Scripts\python.exe experiments/src/runner/run_topic_debate.py `
  --output experiments/artifacts/topic_debate/glm53_smoke_10
```

The pilot uses paid GLM-5.3 through OpenRouter and four AI players. It runs live
clue generation, 20 seconds of free debate, and the standard vote tally against
an isolated SQLite file. The seed varies the round roster and distributes the
imposter across all four speaking positions. The run uses the live public topic
bank and few-shot prompts. Historical database retrieval is off.

`games.jsonl` saves clues, debate, ballots, and request summaries. `metrics.json`
tracks detection, ties, received votes, speaking position, and exact secret-word
mentions. The ten cases are a smoke check for gameplay and clues to investigate.

## AI-only latency benchmark

Run from the repository root using the backend virtual environment. The dedicated
runner starts a single-worker backend for each configuration, creates AI-only
rounds over HTTP, polls through discussion, and explicitly submits votes. It does
not need the frontend. Existing sequential experiments are unchanged.

Quick controlled comparison (ten games, approximately a minute or two):

```powershell
backend/venv/Scripts/python.exe experiments/src/runner/run_latency.py --capacities 1,4 --parallel-rounds 1,4 --delays 0.2 --skip-client-sweep --repetitions 1 --discussion-seconds 8 --no-mlflow
```

Full controlled matrix:

```powershell
backend/venv/Scripts/python.exe experiments/src/runner/run_latency.py
```

Controlled mode is the default. It launches an asynchronous OpenAI-compatible
stub with 200 ms and 1 second delays, uses isolated SQLite test databases, and
runs 15-second discussions. Five repetitions sweep discussion capacities
1/2/4/8 against 1/4 concurrent rounds, plus a separate client-limit sweep of 1/4
with discussion capacity held at four. This full matrix runs 300 games and takes
substantially longer than the quick comparison. `--skip-client-sweep`,
`--capacities`, `--parallel-rounds`, `--client-limits`, `--delays`,
`--repetitions`, and `--discussion-seconds` narrow or extend it.

Use `--scenario rate_limit`, `invalid`, `silence`, `timeout`, or `deadline` for
fault experiments. The first rate-limit, invalid-output, or timeout fault occurs
once per configuration; silence applies to discussion decisions, and deadline
holds discussion responses beyond the deadline. Timeout uses a 21-second delay
to exceed the real inference client's 20-second timeout. These are separate fault
tests, not comparable normal-latency samples. Very short discussions can expire
while HTTP clients are still being constructed; 15 seconds is the controlled
default for that reason.

The paid OpenRouter pilot is explicitly selected:

```powershell
backend/venv/Scripts/python.exe experiments/src/runner/run_latency.py --mode live --llm-config experiments/run_configs/llm_configs/openrouter.json
```

Live mode requires configured OpenRouter credentials and credits. It holds the
model constant, runs 90-second discussions, and randomizes capacities 1/4/8
against 1/4 concurrent rounds: 15 measured games plus one excluded warm-up game.
Use `--model` to override the configured paid model. Routing and token usage are
recorded when returned by the provider. The runner never migrates model settings.
More repetitions cost additional inference calls; this pilot is descriptive.

By default, both modes create independent local test databases, so persistence
timing represents SQLite rather than production PostgreSQL. To measure a
dedicated PostgreSQL test database, set its URL in an environment variable and
pass `--database-url-env LATENCY_TEST_DATABASE_URL`. The runner initializes
additive tables in that database; do not point it at production. Credentials are
not written to benchmark configuration artifacts.

Each run writes under `experiments/latency/results/<run>/` (override with
`--output`):

- `report.html`: standalone interactive tables, p95 queue/HTTP comparison, and
  request-overlap timeline. Open it directly; no web server is needed.
- `events.jsonl`: correlated background timing records across all configurations.
- `rounds.csv`, `turns.csv`, `messages.csv`: phase, agent-turn, publication, and
  first-observation timings. Clues include persistence and ordered-reveal times.
- `params.json`, `metrics.json`: sampling settings, matrix, summaries, failure
  counts, throughput, and outcome rates.
- Per-configuration backend/stub logs, settings, events, and isolated database.

MLflow tracking is enabled by default and uses a local database in the results
directory; `--no-mlflow` keeps the same local reports without tracking. Tracking
failures preserve reports and create `tracking_error.json`. Partial results are
saved after every cell, including failures. Use the process exit status and
`failed_phase`/`error_type` columns to distinguish failed games from completions.
If a batch fails, the runner skips the remaining repetitions of that cell and
stops its backend so unfinished rounds cannot contaminate the next measurements.

Timing events contain identifiers and numeric metadata, not prompts, private
memory, response text, or credentials. Normal backend startup does not enable
this telemetry, and private graph tracing remains disabled.

Interpret total game latency alongside the fixed discussion timer. Shared
discussion capacity is a backend-wide limit; model request limits are per
inference client. HTTP timing excludes the local semaphore wait but includes
network and upstream queueing, so it is not pure model compute time. Scheduler
wait includes deliberate debounce/cooldown/silence waits; `scheduler_dispatch_ms`
isolates the small interval after a turn becomes eligible. Silent, expired,
cancelled, and failed turns remain in the results. Percentiles use nearest rank
and are marked as small samples below 20 observations. Outcome-specific rows
separate successful completions from durations cut short by cancellation.


### Concurrency pilot

The runner now warms every configuration and records batch indexes and source/environment metadata.
Live execution requires a non-resetting OpenRouter key with no more than $5 remaining; the
runner checks this before inference. Use a dedicated key for the pilot.

Controlled pilot (100 measured games):

```powershell
backend/venv/Scripts/python.exe experiments/src/runner/run_latency.py --capacities 1,4 --parallel-rounds 1,4 --delays 0.2,1 --skip-client-sweep --repetitions 5 --discussion-seconds 15 --no-mlflow
```

Live pilot (10 measured games plus excluded warm-ups):

```powershell
backend/venv/Scripts/python.exe experiments/src/runner/run_latency.py --mode live --capacities 1,4 --parallel-rounds 1 --skip-client-sweep --repetitions 5 --discussion-seconds 30 --no-mlflow
```

`opening_measurements.json` retains missing speakers as null. `comparisons.json` and
`findings.md` report matched serial/concurrent opening comparisons, averaging rounds within
batches before taking medians. Incomplete batches are excluded from speedup calculations,
so inspect completion counts too. Throughput excludes gaps between discussion intervals.
Both conditions use asyncio; these experiments measure request overlap, not runtime choice.
Five batches provide descriptive evidence, especially for tail latency.
