"use client";

import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import {
  Discussion, Round, RoundReplay, VoteProgress, VoteResult, createRound, submitDiscussionComment, getRound,
  getRoundReplay, getVoteProgress, submitRoundClue, submitWordFeedback, voteRound,
} from "@/lib/api";
import { playerDisplayName } from "@/lib/player-names";
import { DiscussionComposer } from "./discussion-composer";

type TranscriptMessage = {
  key: string;
  sourceKey: string;
  authorId: string;
  authorName: string;
  text: string;
  isClue: boolean;
  recipientId?: string | null;
  replyTo?: string | null;
  sending?: boolean;
};

const aiMessageIntervalMs = 5000;
const emptyDiscussion: Discussion["messages"] = [];
type PendingComment = {
  key: string;
  sequence: null;
  player_id: "human";
  player_name: string;
  text: string;
  reply_to: string | null;
};
type DiscussionEntry = PendingComment | { key: string; sequence: number };
type VisibleComment = PendingComment | (Discussion["messages"][number] & { key: string });
const emptyQueue = { entries: [] as DiscussionEntry[], lastAiRevealAt: undefined as number | undefined };

function useDiscussionQueue(roundId: string | undefined, messages: Discussion["messages"]) {
  const [{ entries, lastAiRevealAt }, setQueue] = useState(emptyQueue);
  const revealTimer = useRef<number | undefined>(undefined);
  const ordered = useMemo(() => [...messages].sort((a, b) => a.sequence - b.sequence), [messages]);
  const revealed = new Set(entries.map((entry) => entry.sequence));
  const queued = ordered.filter((message) => message.player_id !== "human" && !revealed.has(message.sequence));
  const nextAiSequence = queued[0]?.sequence;
  const bySequence = new Map(ordered.map((message) => [message.sequence, message]));

  useEffect(() => {
    const humanMessages = ordered.filter((message) => message.player_id === "human");
    if (!humanMessages.length) return;
    setQueue((current) => {
      const shown = new Set(current.entries.map((entry) => entry.sequence));
      const added = humanMessages.filter((message) => !shown.has(message.sequence))
        .map(({ sequence }) => ({ key: `discussion:${sequence}`, sequence }));
      return added.length ? { ...current, entries: [...current.entries, ...added] } : current;
    });
  }, [ordered]);

  useEffect(() => {
    if (!roundId || nextAiSequence === undefined) return;
    const delay = lastAiRevealAt === undefined ? 0
      : Math.max(0, Math.ceil(lastAiRevealAt + aiMessageIntervalMs - performance.now()));
    const timer = window.setTimeout(() => {
      const revealedAt = performance.now();
      setQueue((current) => current.entries.some((entry) => entry.sequence === nextAiSequence)
        ? current : {
          entries: [...current.entries, { key: `discussion:${nextAiSequence}`, sequence: nextAiSequence }],
          lastAiRevealAt: revealedAt,
        });
    }, delay);
    revealTimer.current = timer;
    return () => window.clearTimeout(timer);
  }, [roundId, nextAiSequence, lastAiRevealAt]);

  function revealAll() {
    const revealedAt = performance.now();
    setQueue((current) => {
      const shown = new Set(current.entries.map((entry) => entry.sequence));
      const added = queued.filter((message) => !shown.has(message.sequence))
        .map(({ sequence }) => ({ key: `discussion:${sequence}`, sequence }));
      return added.length ? { entries: [...current.entries, ...added], lastAiRevealAt: revealedAt } : current;
    });
  }

  return {
    visibleMessages: entries.flatMap<VisibleComment>((entry) => {
      if (entry.sequence === null) return [entry];
      const message = bySequence.get(entry.sequence);
      return message ? [{ ...message, key: entry.key }] : [];
    }),
    queuedCount: queued.length,
    revealAll,
    addPending: (comment: PendingComment) => setQueue((current) => ({ ...current, entries: [...current.entries, comment] })),
    settlePending: (key: string, sequence?: number) => setQueue((current) => ({
      ...current,
      entries: sequence === undefined ? current.entries.filter((entry) => entry.key !== key)
        : current.entries.map((entry) => entry.key === key ? { key, sequence } : entry),
    })),
    resetQueue: () => {
      window.clearTimeout(revealTimer.current);
      setQueue(emptyQueue);
    },
  };
}

export function GameConsole() {
  const [humanName, setHumanName] = useState("");
  const [round, setRound] = useState<Round | null>(null);
  const [humanClueDraft, setHumanClueDraft] = useState("");
  const [voteResult, setVoteResult] = useState<VoteResult | null>(null);
  const [voteProgress, setVoteProgress] = useState<VoteProgress | null>(null);
  const [replayData, setReplayData] = useState<RoundReplay | null>(null);
  const [replayOpen, setReplayOpen] = useState(false);
  const [replayLoading, setReplayLoading] = useState(false);
  const [replayError, setReplayError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isCreatingRound, setIsCreatingRound] = useState(false);
  const [isSubmittingClue, setIsSubmittingClue] = useState(false);
  const [pendingVoteId, setPendingVoteId] = useState<string | null>(null);
  const [commentDraft, setCommentDraft] = useState("");
  const [commentSent, setCommentSent] = useState(false);
  const [replyTo, setReplyTo] = useState<string | null>(null);
  const [discussionBusy, setDiscussionBusy] = useState(false);
  const [now, setNow] = useState(() => Date.now());
  const transcriptRef = useRef<HTMLOListElement>(null);
  const commentInputRef = useRef<HTMLTextAreaElement>(null);
  const helpRef = useRef<HTMLDialogElement>(null);
  const feedbackRef = useRef<HTMLDialogElement>(null);
  const feedbackShownFor = useRef<string | null>(null);
  const [feedbackError, setFeedbackError] = useState<string | null>(null);
  const [feedbackSaving, setFeedbackSaving] = useState(false);
  const followMessages = useRef(true);
  const actionVersion = useRef(0);
  const actionPending = useRef(false);

  const roundId = round?.id;
  const roundStatus = round?.status;
  const { visibleMessages, queuedCount, revealAll, addPending, settlePending, resetQueue } = useDiscussionQueue(
    roundId, round?.discussion.messages ?? emptyDiscussion,
  );
  const clueCount = round?.turns.reduce((count, turn) => count + turn.responses.length, 0) ?? 0;
  const messageCount = clueCount + visibleMessages.length;
  const pendingPlayer = round?.status === "generating_clues"
    ? round.playing_order.find((player) => player.id === round.current_player_id && player.kind === "agent")
    : undefined;
  const typingPlayer = pendingPlayer && !round?.turns.some((turn) =>
    turn.responses.some((response) => response.agent_id === pendingPlayer.id),
  ) ? pendingPlayer : undefined;

  useEffect(() => {
    const list = transcriptRef.current;
    if (list && followMessages.current) list.scrollTop = list.scrollHeight;
  }, [roundId, messageCount, typingPlayer?.id]);

  useEffect(() => () => { actionVersion.current += 1; }, []);

  useEffect(() => {
    const dialog = feedbackRef.current;
    if (!dialog) return;
    if (roundStatus !== "discussion") return;
    if (roundId && feedbackShownFor.current !== roundId) {
      feedbackShownFor.current = roundId;
      setFeedbackError(null);
      dialog.showModal();
    }
  }, [roundId, roundStatus]);

  useEffect(() => {
    if (!roundId || !["generating_clues", "discussion"].includes(roundStatus ?? "")) return;
    let cancelled = false;
    let fetching = false;
    const interval = window.setInterval(async () => {
      setNow(Date.now());
      if (fetching || actionPending.current) return;
      fetching = true;
      const version = actionVersion.current;
      try {
        const updated = await getRound(roundId);
        if (!cancelled && version === actionVersion.current) setRound(updated);
      } catch (caught) {
        if (!cancelled && version === actionVersion.current) {
          setError(caught instanceof Error ? caught.message : "Could not refresh round");
        }
      } finally {
        fetching = false;
      }
    }, 500);
    return () => { cancelled = true; window.clearInterval(interval); };
  }, [roundId, roundStatus]);

  useEffect(() => {
    if (!roundId || roundStatus !== "ready_to_vote") return;
    const controller = new AbortController();
    let timer: number | undefined;
    async function refresh(id: string) {
      try {
        const progress = await getVoteProgress(id, controller.signal);
        if (!controller.signal.aborted) setVoteProgress(progress);
      } catch {
        // The vote submission handles errors. Keep showing the last known progress.
      } finally {
        if (pendingVoteId && !controller.signal.aborted) timer = window.setTimeout(() => refresh(id), 500);
      }
    }
    void refresh(roundId);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [roundId, roundStatus, pendingVoteId]);

  function beginAction() {
    actionPending.current = true;
    setError(null);
    return ++actionVersion.current;
  }

  function finishAction(version: number) {
    if (version !== actionVersion.current) return;
    actionVersion.current += 1;
    actionPending.current = false;
    setIsCreatingRound(false);
    setIsSubmittingClue(false);
    setPendingVoteId(null);
    setDiscussionBusy(false);
  }

  async function handleCreateRound(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (actionPending.current || !humanName.trim()) return;
    const version = beginAction();
    setIsCreatingRound(true);
    try {
      const created = await createRound(humanName);
      if (version !== actionVersion.current) return;
      followMessages.current = true;
      setRound(created);
      setHumanClueDraft("");
      setCommentDraft("");
      setCommentSent(false);
      setReplyTo(null);
      setNow(Date.now());
      setVoteResult(null);
    } catch (caught) {
      if (version === actionVersion.current) {
        setError(caught instanceof Error ? caught.message : "Could not start the round");
      }
    } finally {
      finishAction(version);
    }
  }

  async function handleSubmitHumanClue(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!round || actionPending.current || !humanClueDraft.trim()) return;
    const version = beginAction();
    setIsSubmittingClue(true);
    try {
      const updated = await submitRoundClue(round.id, humanClueDraft.trim());
      if (version !== actionVersion.current) return;
      setRound(updated);
      setHumanClueDraft("");
    } catch (caught) {
      if (version === actionVersion.current) {
        setError(caught instanceof Error ? caught.message : "Could not submit clue");
      }
    } finally {
      finishAction(version);
    }
  }

  const remaining = round?.discussion.deadline
    ? Math.max(0, Math.ceil((Date.parse(round.discussion.deadline) - now) / 1000)) : 0;
  const discussionOpen = round?.status === "discussion" && remaining > 0;

  async function handleDiscussion(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!round || !discussionOpen || actionPending.current || !commentDraft.trim()) return;
    const version = beginAction();
    setDiscussionBusy(true);
    setCommentSent(false);
    const key = `pending:${version}`;
    const text = commentDraft.trim();
    addPending({ key, sequence: null, player_id: "human",
      player_name: round.playing_order.find((player) => player.id === "human")?.name ?? humanName,
      text, reply_to: replyTo });
    try {
      const updated = await submitDiscussionComment(round.id, text, replyTo ?? undefined);
      if (version !== actionVersion.current) return;
      const previousSequences = new Set(round.discussion.messages.map((message) => message.sequence));
      const sentSequence = updated.discussion.messages.reduce((latest, message) =>
        message.player_id === "human" && message.text === text
          && (message.reply_to ?? null) === replyTo && !previousSequences.has(message.sequence)
          ? Math.max(latest, message.sequence) : latest, 0);
      if (!sentSequence) throw new Error("Could not confirm your comment");
      settlePending(key, sentSequence);
      setRound(updated);
      setCommentSent(true);
      setCommentDraft("");
      setReplyTo(null);
    } catch (caught) {
      if (version === actionVersion.current) {
        settlePending(key);
        setError(caught instanceof Error ? caught.message : "Could not send your comment");
      }
    } finally {
      finishAction(version);
    }
  }

  function selectReply(sourceKey: string | null) {
    setReplyTo(sourceKey);
    commentInputRef.current?.focus();
  }

  function jumpToSource(sourceKey: string) {
    const list = transcriptRef.current;
    const source = document.getElementById(`chat-${sourceKey}`);
    if (!list || !source || !list.contains(source)) return;
    followMessages.current = false;
    source.focus({ preventScroll: true });
    list.scrollTop += source.getBoundingClientRect().top - list.getBoundingClientRect().top - 12;
  }

  async function handleVote(agentId: string) {
    if (round?.status !== "ready_to_vote" || queuedCount || actionPending.current) return;
    const version = beginAction();
    setPendingVoteId(agentId);
    try {
      const result = await voteRound(round.id, agentId);
      if (version !== actionVersion.current) return;
      setVoteResult(result);
      setRound((current) => current ? { ...current, status: "complete" } : current);
    } catch (caught) {
      if (version === actionVersion.current) {
        setError(caught instanceof Error ? caught.message : "Could not submit vote");
      }
    } finally {
      finishAction(version);
    }
  }

  async function handleOpenReplay() {
    if (!round || replayLoading) return;
    setReplayLoading(true);
    setReplayError(null);
    try {
      setReplayData(await getRoundReplay(round.id));
      setReplayOpen(true);
    } catch (caught) {
      setReplayError(caught instanceof Error ? caught.message : "Could not load the replay");
    } finally {
      setReplayLoading(false);
    }
  }

  function resetRound() {
    actionVersion.current += 1;
    actionPending.current = false;
    followMessages.current = true;
    resetQueue();
    setRound(null);
    setHumanClueDraft("");
    setCommentDraft("");
    setCommentSent(false);
    setReplyTo(null);
    setVoteResult(null);
    setVoteProgress(null);
    setReplayData(null);
    setReplayOpen(false);
    setReplayError(null);
    setError(null);
    setIsCreatingRound(false);
    setIsSubmittingClue(false);
    setPendingVoteId(null);
    setDiscussionBusy(false);
    setFeedbackSaving(false);
    setFeedbackError(null);
  }

  async function handleWordFeedback(answer: "yes" | "no") {
    if (!round || feedbackSaving) return;
    const dialog = feedbackRef.current;
    setFeedbackSaving(true);
    setFeedbackError(null);
    try {
      await submitWordFeedback(round.id, answer);
      if (feedbackRef.current === dialog) dialog?.close();
    } catch (caught) {
      if (feedbackRef.current === dialog) {
        setFeedbackError(caught instanceof Error ? caught.message : "Could not save your feedback. Please try again.");
      }
    } finally {
      if (feedbackRef.current === dialog) setFeedbackSaving(false);
    }
  }

  if (!round) {
    return (
      <section className="welcome-screen" aria-labelledby="welcome-title">
        <p className="eyebrow">The Chameleon, but played with AI.</p>
        <h1 id="welcome-title"><span className="brand-accent">llm</span>poster</h1>
        <p className="welcome-description">One secret word. One imposter. Can you tell who is bluffing?</p>
        <form onSubmit={handleCreateRound} className="welcome-form">
          <label className="field">
            <span>Your name</span>
            <input name="humanName" autoComplete="nickname" required maxLength={40}
              value={humanName} onChange={(event) => setHumanName(event.target.value)}
              placeholder="What should the players call you?" disabled={isCreatingRound} />
          </label>
          <button type="submit" className="start-button" disabled={isCreatingRound || !humanName.trim()}>
            {isCreatingRound ? <><TypingDots /> Starting</> : <>Start <svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M5 12h14M13 6l6 6-6 6" /></svg></>}
          </button>
          <p>Give a clue. Talk it out. Cast your vote.</p>
        </form>
        <button type="button" className="secondary-button" onClick={() => helpRef.current?.showModal()}>How to play</button>
        <dialog ref={helpRef} className="help-dialog" aria-labelledby="help-title">
          <h2 id="help-title">How to play</h2>
          <p>One player is the imposter. Everyone else knows the same secret word.</p>
          <ol>
            <li><strong>Read your briefing.</strong> Everyone sees the topic. If you receive the secret word, keep it private.</li>
            <li><strong>Give a clue.</strong> On your turn, share a short clue of 2–5 words. Show you know the word without saying it outright. As the imposter, blend in.</li>
            <li><strong>Talk it out.</strong> During the timed debate, ask questions and share suspicions. You can send comments freely while the AI players discuss.</li>
            <li><strong>Cast your vote.</strong> When discussion ends, choose the player you suspect. Catch the imposter to win; as the imposter, avoid the group vote.</li>
          </ol>
          <form method="dialog"><button type="submit" autoFocus>Got it</button></form>
        </dialog>
        {isCreatingRound && <span className="sr-only" role="status">Starting your round</span>}
        {error && <p className="error" role="alert">{error}</p>}
      </section>
    );
  }

  const displayName = (id: string | null, fallback: string) =>
    playerDisplayName(round.playing_order, id, fallback);
  const identityTitle = (id: string | null, fallback: string) => {
    const original = round.playing_order.find((player) => player.id === id)?.name ?? fallback;
    return original === displayName(id, fallback) ? undefined : `Original name: ${original}`;
  };
  const transcript: TranscriptMessage[] = [
    ...round.turns.flatMap((turn) => turn.responses.map((response) => ({
      key: `clue:${response.agent_id}`, sourceKey: `clue:${response.agent_id}`, authorId: response.agent_id,
      authorName: response.agent_name, text: response.agent_response, isClue: true,
    }))),
    ...visibleMessages.map((message) => ({
      key: message.key, sourceKey: message.sequence === null ? message.key : `discussion:${message.sequence}`,
      authorId: message.player_id,
      authorName: message.player_name, text: message.text, isClue: false,
      recipientId: message.sequence === null ? undefined : message.recipient_player_id,
      replyTo: message.reply_to, sending: message.sequence === null,
    })),
  ];
  const messagesBySource = new Map(transcript.filter((message) => !message.sending)
    .map((message) => [message.sourceKey, message]));
  const selectedSource = replyTo ? messagesBySource.get(replyTo) : undefined;
  const replyLabel = (source: TranscriptMessage) => {
    if (source.authorId === "human") return source.isClue ? "Replying to your clue" : "Replying to you";
    const author = displayName(source.authorId, source.authorName);
    return source.isClue ? `Replying to ${author}’s clue` : `Replying to ${author}`;
  };
  const selectedVote = round.playing_order.find((player) => player.id === (pendingVoteId ?? voteProgress?.voted_agent_id));
  const visibleVotes = voteResult?.agent_votes ?? voteProgress?.agent_votes ?? [];
  const pendingAgentIds = voteResult ? [] : voteProgress?.pending_agent_ids ?? [];
  const statusText = pendingVoteId ? "Waiting for player votes…"
    : round.status === "awaiting_human_clue" ? "Your turn. Share a short clue."
    : round.status === "discussion" ? (discussionOpen ? "Talk it out. Who is bluffing?" : "Discussion is closing...")
    : round.status === "ready_to_vote" ? (selectedVote ? "Your vote is locked. Retry to finish collecting votes."
      : queuedCount ? "Read the remaining messages before voting." : "Time to vote. Choose the player you suspect.")
    : round.status === "complete" ? "Round complete. The votes are in."
    : round.status === "generation_failed" ? "The clues couldn't be completed. Start a new round to try again."
    : "";

  if (replayOpen && replayData) {
    return <div className="game-screen">
      <header className="header game-header">
        <h1><span className="brand-accent">llm</span>poster</h1>
      </header>
      <RoundReplayView data={replayData} players={round.playing_order}
        onBack={() => setReplayOpen(false)} onNewRound={resetRound} />
    </div>;
  }

  return (
    <div className="game-screen">
      <dialog ref={feedbackRef} className="help-dialog word-feedback-dialog"
        aria-labelledby="word-feedback-title" aria-describedby="word-feedback-question"
        aria-busy={feedbackSaving} onCancel={(event) => { if (feedbackSaving) event.preventDefault(); }}>
        <h2 id="word-feedback-title">Quick word feedback</h2>
        <p>{round.user_role === "imposter" ? "Topic" : "Your word"}: <strong>{round.visible_word ?? round.topic}</strong></p>
        <p id="word-feedback-question">{round.user_role === "imposter" ? "Was this topic useful for the round?" : "Was this a good secret word for the round?"}</p>
        <div className="actions">
          <button type="button" disabled={feedbackSaving} onClick={() => handleWordFeedback("yes")}>Yes</button>
          <button type="button" className="secondary-button" disabled={feedbackSaving} onClick={() => handleWordFeedback("no")}>No</button>
        </div>
        {feedbackSaving && <p role="status">Saving your feedback...</p>}
        {feedbackError && <p className="error" role="alert">{feedbackError}</p>}
      </dialog>
      <header className="header game-header">
        <h1><span className="brand-accent">llm</span>poster</h1>
        {round.status !== "complete" && <button type="button" className="secondary-button" onClick={resetRound}>New Round</button>}
      </header>
      <section className="game-layout">
        <aside className="table-panel">
          <div className="panel-heading"><p className="eyebrow">At the table</p><h2>Players</h2></div>
          <ul className="player-list">
            {round.playing_order.map((player) => {
              const name = displayName(player.id, player.name);
              const current = round.current_player_id === player.id
                && ["generating_clues", "awaiting_human_clue"].includes(round.status);
              return (
                <li key={player.id} className={current ? "current-player" : undefined}>
                  <span className={`seat-token ${player.kind}`} aria-hidden="true">{name[0]}</span>
                  <div>
                    <strong title={identityTitle(player.id, player.name)}>{name}</strong>
                    <span>{current && player.kind === "human" ? "Your turn" : player.kind === "human" ? "Player" : "AI player"}</span>
                  </div>
                </li>
              );
            })}
          </ul>
        </aside>
        <section className="round-panel" aria-labelledby="round-heading">
          <div className="panel-heading"><p className="eyebrow">Round {round.id.slice(0, 8)}</p><h2 id="round-heading">Find the imposter</h2></div>
          <div className="round-brief">
            <span>Public topic</span>
            <strong>{round.topic}</strong>
            <span>{round.user_role === "imposter" ? "You are the imposter" : `Your secret word: ${round.visible_word}`}</span>
          </div>
          <section className="chat-panel" aria-labelledby="conversation-heading">
            <div className="chat-heading conversation-heading">
              <h2 id="conversation-heading">Conversation</h2>
              {round.discussion.deadline && <span className="discussion-timer" role="timer">
                {round.status === "discussion" ? `${remaining}s remaining` : "Discussion closed"}
              </span>}
              {queuedCount > 0 && <button type="button" className="secondary-button show-queued-messages"
                aria-controls="conversation-transcript" onClick={() => {
                  transcriptRef.current?.focus({ preventScroll: true });
                  revealAll();
                }}>Show {queuedCount} queued {queuedCount === 1 ? "message" : "messages"}</button>}
            </div>
            <ol id="conversation-transcript" ref={transcriptRef} tabIndex={-1} className="chat-thread conversation-thread" aria-live="polite"
              aria-relevant="additions" aria-label="Clues and discussion"
              onScroll={(event) => {
                const list = event.currentTarget;
                followMessages.current = list.scrollHeight - list.scrollTop - list.clientHeight < 60;
              }}>
              {transcript.map((message) => {
                const source = message.replyTo ? messagesBySource.get(message.replyTo) : undefined;
                const name = displayName(message.authorId, message.authorName);
                const recipient = round.playing_order.find((player) => player.id === message.recipientId);
                const addressedToYou = message.recipientId === "human";
                return <ChatMessage key={`${round.id}:${message.key}`} sourceKey={message.sending ? undefined : message.sourceKey}
                  name={name} originalName={message.authorName} human={message.authorId === "human"}
                  addressedToYou={addressedToYou}
                  replyAction={discussionOpen && message.authorId !== "human" && <button type="button" className="reply-action"
                    aria-label={message.isClue ? `Reply to ${name}’s clue` : `Reply to ${name}’s message`}
                    disabled={discussionBusy} onClick={() => selectReply(message.sourceKey)}>Reply</button>}>
                  {source ? <button type="button" className="reply-quote" onClick={() => jumpToSource(source.sourceKey)}>
                    <span>{replyLabel(source)}</span><span className="reply-excerpt">{source.text}</span>
                  </button> : recipient && <span className="reply-recipient">{addressedToYou ? "To you" : `To ${recipient.name}`}</span>}
                  <p>{message.text}</p>
                  {message.sending && <span className="chat-send-status">Sending…</span>}
                </ChatMessage>;
              })}
              {messageCount === 0 && !typingPlayer && <li className="chat-empty">Your conversation starts with a clue.</li>}
              {typingPlayer && <ChatMessage key={`typing:${typingPlayer.id}`} name={displayName(typingPlayer.id, typingPlayer.name)} originalName={typingPlayer.name}>
                <div className="typing-indicator" role="status">
                  <TypingDots /><span className="sr-only">Waiting for {displayName(typingPlayer.id, typingPlayer.name)}'s clue</span>
                </div>
              </ChatMessage>}
            </ol>
            <div className="chat-composer">
              {statusText && <p className={`game-status ${round.status === "generation_failed" ? "error" : ""}`} role="status">{statusText}</p>}
              {commentSent && <p className="game-status" role="status">Message sent.</p>}
              {round.status === "awaiting_human_clue" && <form className="game-form" onSubmit={handleSubmitHumanClue}>
                <label className="field"><span>Your clue</span>
                  <textarea maxLength={200} value={humanClueDraft} disabled={isSubmittingClue}
                    onChange={(event) => setHumanClueDraft(event.target.value)} placeholder="Add your own 2-5 word clue." />
                </label>
                <div className="actions"><button type="submit" disabled={!humanClueDraft.trim() || isSubmittingClue}>
                  {isSubmittingClue ? "Submitting..." : "Lock Clue"}
                </button></div>
              </form>}
              {discussionOpen && <DiscussionComposer key={round.id} draft={commentDraft}
                onChange={(draft) => { setCommentDraft(draft); setCommentSent(false); }}
                busy={discussionBusy} onSubmit={handleDiscussion} inputRef={commentInputRef}
                replyPreview={selectedSource && <div className="composer-reply">
                  <div className="reply-quote"><span>{replyLabel(selectedSource)}</span>
                    <span className="reply-excerpt">{selectedSource.text}</span></div>
                  <button type="button" className="reply-action" aria-label="Cancel reply" disabled={discussionBusy}
                    onClick={() => selectReply(null)}>Cancel</button>
                </div>} />}
              {!discussionOpen && commentDraft && <div className="unsent-draft"><strong>Unsent draft</strong>
                {selectedSource && <div>{replyLabel(selectedSource)}</div>}<p>{commentDraft}</p></div>}
              {round.discussion.error && <p role="alert" className="error">{round.discussion.error}</p>}
            </div>
          </section>
          {(round.status === "ready_to_vote" || round.status === "complete") && <section className="vote-panel">
            <div className="panel-heading"><p className="eyebrow">Vote</p><h2>{voteResult ? "Voting results" : selectedVote ? "Collecting votes" : "Choose the imposter"}</h2></div>
            {voteResult ? <div className={voteResult.imposter_won ? "vote-result imposter" : "vote-result players"}>
              <strong>{voteResult.imposter_won ? "Imposter wins" : "Players win"}</strong>
              <span>Group vote: <span title={identityTitle(voteResult.group_voted_player_id, voteResult.group_voted_player_name ?? "No consensus")}>
                {displayName(voteResult.group_voted_player_id, voteResult.group_voted_player_name ?? "No consensus")}
              </span>.</span>
              <span>Secret word: {voteResult.secret_word}.</span>
              <span>The imposter was <span title={identityTitle(null, voteResult.imposter_was)}>{displayName(null, voteResult.imposter_was)}</span>.</span>
              <div className="actions end-game-actions">
                <button type="button" onClick={handleOpenReplay} disabled={replayLoading}>
                  {replayLoading ? "Loading replay..." : "Replay round"}
                </button>
                <button type="button" className="secondary-button" onClick={resetRound}>New round</button>
              </div>
            </div> : selectedVote ? <div className="vote-result vote-pending">
              <strong>Your selection</strong>
              <span title={identityTitle(selectedVote.id, selectedVote.name)}>{displayName(selectedVote.id, selectedVote.name)}</span>
              {pendingVoteId ? <TypingDots /> : <button type="button" disabled={queuedCount > 0}
                onClick={() => handleVote(selectedVote.id)}>Retry vote collection</button>}
            </div> : <div className="vote-grid">
              {round.playing_order.filter((player) => player.kind === "agent").map((player) => <button
                key={player.id} type="button" className="vote-button" title={identityTitle(player.id, player.name)}
                disabled={queuedCount > 0} onClick={() => handleVote(player.id)}>{displayName(player.id, player.name)}</button>)}
            </div>}
            {(voteResult || visibleVotes.length > 0 || pendingAgentIds.length > 0) && <div className="agent-votes">
              {voteResult && <><strong>Vote count</strong><ul>{voteResult.vote_counts.map((count) => <li key={count.player_id}>
                <span title={identityTitle(count.player_id, count.player_name)}>{displayName(count.player_id, count.player_name)}</span>
                <p>{count.votes} vote{count.votes === 1 ? "" : "s"}</p>
              </li>)}</ul></>}
              <strong role="status">{voteResult ? "Player votes" : `Player votes · ${visibleVotes.length} of ${visibleVotes.length + pendingAgentIds.length} ready`}</strong>
              <ul>{visibleVotes.map((vote) => <li key={vote.voter_agent_id}>
                <span title={identityTitle(vote.voter_agent_id, vote.voter_agent_name)}>{displayName(vote.voter_agent_id, vote.voter_agent_name)}</span>
                <p title={identityTitle(vote.voted_for, vote.voted_for)}>{displayName(vote.voted_for, vote.voted_for)}</p>
              </li>)}{pendingAgentIds.map((id) => <li key={id}>
                <span title={identityTitle(id, id)}>{displayName(id, id)}</span><p>Waiting…</p>
              </li>)}</ul>
            </div>}
          </section>}
          {replayError && <p className="error" role="alert">{replayError}</p>}
          {error && <p className="error" role="alert">{error}</p>}
        </section>
      </section>
    </div>
  );
}

const replayPercent = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 1 });

function RoundReplayView({ data, players, onBack, onNewRound }: {
  data: RoundReplay;
  players: Round["playing_order"];
  onBack: () => void;
  onNewRound: () => void;
}) {
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const transcriptRef = useRef<HTMLDetailsElement>(null);
  const thought = data.thoughts[index];
  const priorThought = thought && [...data.thoughts.slice(0, index)].reverse()
    .find((item) => item.agent_id === thought.agent_id);
  const previousThrough = index > 0
    ? Math.max(...data.thoughts.slice(0, index).map((item) => item.processed_through)) : 0;
  const newMessages = thought ? data.messages.filter((message) =>
    message.sequence > previousThrough && message.sequence <= thought.processed_through) : [];
  const latestThoughts = new Map<string, RoundReplay["thoughts"][number]>();
  for (const update of data.thoughts.slice(0, index + 1)) {
    latestThoughts.set(update.agent_id, update);
  }

  useEffect(() => {
    if (!playing || data.thoughts.length < 2) return;
    const timer = window.setInterval(() => setIndex((current) => {
      if (current >= data.thoughts.length - 1) {
        window.setTimeout(() => setPlaying(false), 0);
        return current;
      }
      return current + 1;
    }), 1800);
    return () => window.clearInterval(timer);
  }, [playing, data.thoughts.length]);

  return <section className="replay-screen" aria-labelledby="replay-title">
    <div className="replay-heading">
      <div><p className="eyebrow">Round replay</p><h2 id="replay-title">How suspicions shifted</h2></div>
      <div className="actions">
        <button type="button" className="secondary-button" onClick={onBack}>Back to results</button>
        <button type="button" onClick={onNewRound}>New round</button>
      </div>
    </div>
    {data.thoughts.length === 0 ? <div className="replay-empty" role="status">
      <p>No replay data is available for this round.</p>
      <button type="button" className="secondary-button" onClick={onBack}>Back to results</button>
    </div> : <>
      <section className="replay-controls" aria-label="Replay controls">
        <div className="actions">
          <button type="button" className="secondary-button" disabled={index === 0}
            onClick={() => { setPlaying(false); setIndex((current) => Math.max(0, current - 1)); }}>Previous update</button>
          <button type="button" onClick={() => setPlaying((current) => !current)}>{playing ? "Pause" : "Play"}</button>
          <button type="button" className="secondary-button" disabled={index >= data.thoughts.length - 1}
            onClick={() => { setPlaying(false); setIndex((current) => Math.min(data.thoughts.length - 1, current + 1)); }}>Next update</button>
        </div>
        <label className="replay-range">
          <span>Update {index + 1} of {data.thoughts.length}</span>
          <input aria-label="Replay timeline" type="range" min={0} max={data.thoughts.length - 1}
            value={index} onChange={(event) => { setPlaying(false); setIndex(Number(event.target.value)); }} />
        </label>
      </section>
      <section className="replay-dashboard" aria-labelledby="replay-dashboard-title">
        <h3 id="replay-dashboard-title">Agent suspicions</h3>
        <p className="replay-muted">Bars show each player’s estimated chance of being the imposter.
          For the imposter, they show how plausible it would be to accuse each player.</p>
        <div className="replay-charts">
          {data.agents.map((agent) => {
            const latest = latestThoughts.get(agent.player_id);
            const active = thought?.agent_id === agent.player_id;
            return <section key={agent.player_id} className="replay-chart" data-active={active}
              aria-labelledby={`replay-agent-${agent.player_id}`}>
              <div className="replay-chart-heading">
                <h4 id={`replay-agent-${agent.player_id}`}>{agent.player_name}</h4>
                <span className="replay-role">{agent.role === "imposter" ? "Imposter" : "Player"}</span>
              </div>
              <p className="replay-chart-status">{latest
                ? `${active ? "Current update" : "Last update"} · ${latest.processed_through === 0
                  ? "After clues" : `After comment ${latest.processed_through}`}`
                : "Awaiting first update"}</p>
              {latest && (latest.probabilities ? <ul className="replay-bars">
                {players.map((player) => {
                  const probability = latest.probabilities?.[player.id];
                  if (probability === undefined) return null;
                  return <li key={player.id}>
                    <span className="replay-bar-label">
                      <span>{player.name}</span>
                      <span>{replayPercent.format(probability)}</span>
                    </span>
                    <span className="replay-bar-track" aria-hidden="true">
                      <span style={{ width: `${100 * probability}%` }} />
                    </span>
                  </li>;
                })}
              </ul> : <p className="replay-muted">No probabilities recorded for this update.</p>)}
            </section>;
          })}
        </div>
      </section>
      {thought && <>
        <section className="replay-card" aria-labelledby="suspicion-heading">
          <p className="eyebrow">After comment {thought.processed_through}</p>
          <h3>{thought.agent_name} <span className="replay-role">{thought.role === "imposter" ? "Imposter" : "Player"}</span></h3>
          <h4 id="suspicion-heading">Current suspicions</h4>
          {thought.suspicions.length ? <ul className="suspicion-list">{thought.suspicions.map((suspicion, suspicionIndex) => {
            const prior = priorThought?.suspicions.find((item) => item.player_id === suspicion.player_id);
            return <li key={`${suspicion.player_id}:${suspicionIndex}`}>
              <strong>{suspicion.player_name}</strong><p>{suspicion.text}</p>
              {prior && prior.text !== suspicion.text && <span className="suspicion-change">Updated since this agent’s previous turn</span>}
              {suspicion.evidence.length > 0 && <div className="evidence-links">
                <span>Evidence</span>{suspicion.evidence.map((sequence) => <a key={sequence}
                  href={`#replay-message-${sequence}`}
                  onClick={() => { if (transcriptRef.current) transcriptRef.current.open = true; }}>
                  Comment {sequence}
                </a>)}
              </div>}
            </li>;
          })}</ul> : <p>No suspicions recorded at this point.</p>}
          {priorThought && <p className="replay-prior">Previous update: {priorThought.suspicions.map((item) => item.player_name).join(", ") || "no named suspicions"}</p>}
        </section>
        <details className="replay-card replay-disclosure">
          <summary>Comments reviewed ({newMessages.length})</summary>
          <p className="replay-muted">This agent processed debate through comment {thought.processed_through}.</p>
          {newMessages.length ? <ol className="replay-comments">{newMessages.map((message) => <li key={message.sequence}>
            <strong>{message.player_name}</strong><p>{message.text}</p>
          </li>)}</ol> : <p className="replay-muted">No newly processed comments since the previous update.</p>}
        </details>
      </>}
      <details className="replay-transcript replay-disclosure" ref={transcriptRef}>
        <summary>Debate transcript ({data.messages.length})</summary>
        <ol>{data.messages.map((message) => <li id={`replay-message-${message.sequence}`} key={message.id}>
          <span>Comment {message.sequence}</span><strong>{message.player_name}</strong><p>{message.text}</p>
        </li>)}</ol>
      </details>
    </>}
  </section>;
}

function TypingDots() {
  return <span className="typing-dots" aria-hidden="true"><span /><span /><span /></span>;
}

function ChatMessage({ name, originalName, human = false, addressedToYou = false, sourceKey, replyAction, children }: {
  name: string; originalName: string; human?: boolean; addressedToYou?: boolean;
  sourceKey?: string; replyAction?: React.ReactNode; children: React.ReactNode;
}) {
  return <li className={`chat-message ${human ? "human" : "agent"}${addressedToYou ? " addressed-to-you" : ""}`}
    id={sourceKey ? `chat-${sourceKey}` : undefined} tabIndex={sourceKey ? -1 : undefined}>
    <div className="chat-avatar" aria-hidden="true">{name[0]}</div>
    <div className="chat-bubble">
      <div className="chat-message-header">
        <strong title={originalName === name ? undefined : `Original name: ${originalName}`}>{name}</strong>
        {replyAction}
      </div>
      {children}
    </div>
  </li>;
}
