function getApiBaseUrl() {
  if (typeof window === "undefined") {
    return (
      process.env.INTERNAL_API_BASE_URL ??
      process.env.NEXT_PUBLIC_API_BASE_URL ??
      "http://localhost:8000"
    );
  }

  return process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";
}

export type AgentTurnResponse = {
  agent_id: string;
  agent_name: string;
  agent_response: string;
  inference_mode: string;
};

export type RoundPlayer = {
  id: string;
  name: string;
  kind: "human" | "agent";
};

export type Turn = {
  id: string;
  sequence: number;
  user_prompt: string;
  responses: AgentTurnResponse[];
  created_at: string;
};

export type Discussion = {
  deadline: string | null;
  error: string | null;
  messages: {
    id: string;
    player_id: string;
    player_name: string;
    text: string;
    sequence: number;
    inference_mode: string;
    created_at: string;
    recipient_player_id?: string | null;
    reply_to?: string | null;
  }[];
};

export type Round = {
  id: string;
  visible_word: string | null;
  topic: string;
  user_role: "player" | "imposter";
  status: string;
  playing_order: RoundPlayer[];
  current_player_id: string | null;
  current_player_name: string | null;
  discussion: Discussion;
  turns: Turn[];
  created_at: string;
};

export type AgentVote = {
  voter_agent_id: string;
  voter_agent_name: string;
  voted_for: string;
  inference_mode: string;
};

export type VoteProgress = {
  voted_agent_id: string | null;
  agent_votes: AgentVote[];
  pending_agent_ids: string[];
};

export type VoteCount = {
  player_id: string;
  player_name: string;
  votes: number;
};

export type VoteResult = {
  voted_agent_id: string;
  voted_agent_name: string;
  secret_word: string;
  imposter_was: string;
  agent_votes: AgentVote[];
  vote_counts: VoteCount[];
  group_voted_player_id: string | null;
  group_voted_player_name: string | null;
  imposter_won: boolean;
  round_winner: "players" | "imposter";
};

export type ReplayThought = {
  agent_id: string;
  agent_name: string;
  role: "regular" | "imposter";
  memory_version: number;
  processed_through: number;
  created_at: string;
  probabilities: Record<string, number> | null;
  suspicions: {
    player_id: string;
    player_name: string;
    text: string;
    evidence: number[];
  }[];
};

export type RoundReplay = {
  round_id: string;
  agents: { player_id: string; player_name: string; role: "regular" | "imposter" }[];
  messages: Discussion["messages"];
  thoughts: ReplayThought[];
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${getApiBaseUrl()}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...init?.headers,
    },
    cache: "no-store",
  });

  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `API request failed: ${response.status}`);
  }

  return response.json() as Promise<T>;
}

export function createRound(humanName: string) {
  return request<Round>("/rounds", {
    method: "POST",
    body: JSON.stringify({ human_name: humanName.trim() }),
  });
}

export function getRound(roundId: string) {
  return request<Round>(`/rounds/${roundId}`);
}

export function getRoundReplay(roundId: string) {
  return request<RoundReplay>(`/rounds/${roundId}/replay`);
}

export function submitRoundClue(roundId: string, clue: string) {
  return request<Round>(`/rounds/${roundId}/clue`, {
    method: "POST",
    body: JSON.stringify({ clue }),
  });
}

export function voteRound(roundId: string, agentId: string) {
  return request<VoteResult>(`/rounds/${roundId}/vote`, {
    method: "POST",
    body: JSON.stringify({ agent_id: agentId }),
  });
}

export function getVoteProgress(roundId: string, signal: AbortSignal) {
  return request<VoteProgress>(`/rounds/${roundId}/vote/progress`, { signal });
}

export function submitDiscussionComment(roundId: string, text: string, replyTo?: string) {
  return request<Round>(`/rounds/${roundId}/discussion`, {
    method: "POST",
    body: JSON.stringify({ text, reply_to: replyTo }),
  });
}

export function submitWordFeedback(roundId: string, answer: "yes" | "no") {
  return request<{ round_id: string; answer: "yes" | "no" }>(`/rounds/${roundId}/word-feedback`, {
    method: "POST",
    body: JSON.stringify({ answer }),
  });
}
