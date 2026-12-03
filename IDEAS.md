# LLMposter ideas

## 1. Make agents smarter and more strategic

The first goal is to make the agents feel like attentive opponents. They should ask questions that could change a vote, notice contradictions, defend their own clues, concede when given a good answer, and stay quiet when someone has already made their point. Give the cast distinct habits, such as a skeptic who asks for evidence, a mediator who draws out quieter players, and a provocateur who tests reactions. Each personality should work in either role.

- **Start with prompting and memory.** Give informed agents a leading suspect, a plausible alternative, and evidence for and against each. Retrieve the original clue or reply when it matters. Ask the agent to choose a move such as ask, challenge, defend, concede, or pass in the existing debate call.
- **Track beliefs explicitly.** For an informed agent, score each possible imposter and link each change to evidence the agent has seen. Count a repeated accusation based on the same evidence once. For the imposter, track possible secret words and which players appear to suspect it, using its hint and the public conversation.
- **Compare against the current agents.** Hold the model fixed, replay the same discussion snapshots, and test whether the agent distinguishes a real contradiction from a repeated accusation. Rotate words, roles, and seats in full games. Measure detection, bluff survival, word leakage, repetition, latency, and token cost. Use blind human comparisons to judge which replies feel more natural and which opponents people want to play again.
- **Train a selector if prompting plateaus.** Generate a few candidate moves, including silence, and start with a lightweight ranker trained on human preferences. Later, test reinforcement learning with rewards for specific skills, such as revising suspicion when new evidence warrants it.

Research starting points include role-specific prompting in [Who is the Spy?](https://arxiv.org/html/2503.15235), [ReCon's perspective-taking prompts](https://aclanthology.org/2024.findings-acl.591/), [Werewolf memory retrieval](https://arxiv.org/html/2309.04658), [GRAIL's explicit belief tracking](https://arxiv.org/html/2506.17788), [Werewolf action selection with RL](https://arxiv.org/html/2310.18940), and [Chameleon clue concealment](https://arxiv.org/html/2501.19398).

## 2. Design a free-flow debate platform

Build a debate experience where users can argue naturally with multiple agents. Use the game's existing timed discussion as the first testbed. A person should be able to ask a direct question, clarify a claim, or challenge an accusation and get a response that follows the conversation.

- Let addressed agents answer first when it makes sense. Give other agents room to listen, jump in with new evidence, or wait. Test how the table handles interruptions, overlapping responses, pauses, and topic changes.
- Keep replies tied to the exchange they address. When the conversation moves on while an agent is composing, let it reconsider whether the reply still belongs. Avoid bursts of parallel summaries and repeated accusations.
- Support typing and dictation. The live mic waveform and five-second silence timeout provide feedback while speaking. Use human playtests to see whether players can finish a thought, get an answer to a direct question, and redirect a conversation in progress.

## 3. Add post-round replay and analytics

Lead with **How the table read your clue**. Show who suspected the player, which evidence each agent cited, what changed during discussion, and how that led to the final vote. Link belief changes to the exact clue or message, and let players inspect the full timeline after the role and word reveal.

- Record concise decision summaries during play. Capture the clue tactic and clues already seen, committed belief changes even when the agent stayed silent, and the final vote with cited evidence. Reveal these summaries after voting is complete.
- Begin each timeline at the agent's first recorded assessment. When it processes several messages together, show the batch it saw and the evidence it cited. Use controlled replay experiments that change one clue or reply at a time to test its effect on beliefs.
- Make the replay useful for both play and research. Start with the clue, the first meaningful change, and the final vote. Use the detailed timeline to compare new agent strategies with the baseline.

## 4. Give agents distinct voices with CPU TTS

Use a stable voice for each agent. Start with spoken clues and optional playback for discussion. Benchmark Piper on the deployment CPU, audition Pocket TTS Small and Kokoro, and use browser speech synthesis for a quick prototype if useful.

Start audio generation when the text is published. Measure publication-to-playback time for a single line and a burst. Aim for under one second for a short line on a warm worker when the playback queue is empty. If discussion autoplay works in playtests, use one speaker at a time and skip queued clips that arrive too late to be useful.

## 5. Build invite-only multiplayer with agent seats

Start with two friends joining through an invite link and agents filling the remaining seats. Keep the server authoritative for the shared phase, timers, and authorship. Give each player their own role view and let them rejoin the same seat after a refresh. Add rematches so a playtest can answer whether two humans make the table more interesting and whether they want another round.
