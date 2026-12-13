import { expect, test } from "@playwright/test";

const round = {
  id: "round-1",
  visible_word: "satellite",
  topic: "Space and astronomy",
  user_role: "player",
  prompt_technique: "few_shot",
  status: "ready_to_vote",
  discussion: {
    deadline: "2026-12-09T12:00:00Z",
    error: null,
    messages: [
      { id: "message-1", player_id: "human", player_name: "You", text: "I saw a pattern in that explanation.", sequence: 1, inference_mode: "human", created_at: "2026-12-09T12:00:00Z" },
      { id: "message-2", player_id: "agent_b", player_name: "Morgan", text: "That pattern does make sense.", sequence: 2, inference_mode: "fake", created_at: "2026-12-09T12:00:01Z" },
    ],
  },
  playing_order: [
    { id: "human", name: "You", kind: "human" },
    { id: "agent_a", name: "Alex", kind: "agent" },
    { id: "agent_b", name: "Morgan", kind: "agent" },
  ],
  current_player_id: null,
  current_player_name: null,
  turns: [{
    id: "turn-1", sequence: 1, user_prompt: "Give your clue now.", created_at: "2026-12-09T11:59:00Z",
    responses: [
      { agent_id: "agent_a", agent_name: "Alex", agent_response: "Orbiting path", inference_mode: "fake" },
      { agent_id: "agent_b", agent_name: "Morgan", agent_response: "Beyond the clouds", inference_mode: "fake" },
    ],
  }],
  created_at: "2026-12-09T11:58:00Z",
};

const result = {
  voted_agent_id: "agent_a",
  voted_agent_name: "Alex",
  secret_word: "satellite",
  imposter_was: "Morgan",
  agent_votes: [{ voter_agent_id: "agent_a", voter_agent_name: "Alex", voted_for: "agent_b", inference_mode: "fake" }],
  vote_counts: [
    { player_id: "agent_b", player_name: "Morgan", votes: 2 },
    { player_id: "agent_a", player_name: "Alex", votes: 1 },
  ],
  group_voted_player_id: "agent_b",
  group_voted_player_name: "Morgan",
  imposter_won: false,
  round_winner: "players",
};

const replay = {
  round_id: "round-1",
  agents: [
    { player_id: "agent_a", player_name: "Alex", role: "regular" },
    { player_id: "agent_b", player_name: "Morgan", role: "imposter" },
  ],
  messages: round.discussion.messages,
  thoughts: [
    {
      agent_id: "agent_a", agent_name: "Alex", role: "regular", memory_version: 1,
      processed_through: 1, created_at: "2026-12-09T12:00:02Z",
      probabilities: { human: 0.75, agent_b: 0.25 },
      suspicions: [{ player_id: "human", player_name: "You", text: "The argument sounds rehearsed.", evidence: [1] }],
    },
    {
      agent_id: "agent_a", agent_name: "Alex", role: "regular", memory_version: 2,
      processed_through: 2, created_at: "2026-12-09T12:00:03Z",
      probabilities: { human: 0, agent_b: 1 },
      suspicions: [{ player_id: "agent_b", player_name: "Morgan", text: "Morgan's reply avoided the detail.", evidence: [2] }],
    },
    {
      agent_id: "agent_b", agent_name: "Morgan", role: "imposter", memory_version: 1,
      processed_through: 2, created_at: "2026-12-09T12:00:04Z",
      probabilities: { human: 0.4, agent_a: 0.6 },
      suspicions: [{ player_id: "agent_a", player_name: "Alex", text: "Alex left too much unstated.", evidence: [1, 2] }],
    },
    {
      agent_id: "agent_a", agent_name: "Alex", role: "regular", memory_version: 3,
      processed_through: 2, created_at: "2026-12-09T12:00:05Z",
      probabilities: null, suspicions: [],
    },
  ],
};

test("completed round can replay suspicion changes, evidence, results, and new round", async ({ page }) => {
  let createCount = 0;
  await page.route("**/rounds", async (route) => {
    if (route.request().method() === "POST") {
      createCount += 1;
      await route.fulfill({ json: round });
      return;
    }
    await route.continue();
  });
  await page.route("**/rounds/round-1/vote/progress", (route) => route.fulfill({
    json: { voted_agent_id: null, agent_votes: [], pending_agent_ids: [] },
  }));
  await page.route("**/rounds/round-1/vote", (route) => route.fulfill({ json: result }));
  await page.route("**/rounds/round-1/replay", (route) => route.fulfill({ json: replay }));

  await page.goto("/");
  await page.getByLabel("Your name").fill("You");
  await page.getByRole("button", { name: /^Start/ }).click();
  await page.getByRole("button", { name: "Alex" }).click();
  await expect(page.getByText("Players win")).toBeVisible();
  await expect(page.getByRole("button", { name: "Replay round" })).toBeVisible();
  await expect(page.getByRole("button", { name: "New round" })).toBeVisible();

  await page.getByRole("button", { name: "Replay round" }).click();
  await expect(page.getByRole("heading", { name: "How suspicions shifted" })).toBeVisible();
  const alexChart = page.getByRole("region", { name: "Alex", exact: true });
  const morganChart = page.getByRole("region", { name: "Morgan", exact: true });
  await expect(alexChart.getByText("75%", { exact: true })).toBeVisible();
  await expect(alexChart.getByText("25%", { exact: true })).toBeVisible();
  await expect(morganChart.getByText("Awaiting first update")).toBeVisible();
  await expect(page.getByText("The argument sounds rehearsed.")).toBeVisible();
  const reviewedComment = page.locator(".replay-comments").getByText(round.discussion.messages[0].text);
  const transcriptComment = page.locator("#replay-message-2");
  await expect(reviewedComment).toBeHidden();
  await expect(transcriptComment).toBeHidden();
  await page.getByText("Comments reviewed (1)", { exact: true }).click();
  await expect(reviewedComment).toBeVisible();
  await page.getByText("Comments reviewed (1)", { exact: true }).click();
  await page.getByRole("button", { name: "Next update" }).click();
  await expect(alexChart.getByText("100%", { exact: true })).toBeVisible();
  await expect(alexChart.getByText("0%", { exact: true })).toBeVisible();
  await expect(page.getByText("Morgan's reply avoided the detail.")).toBeVisible();
  await page.getByRole("link", { name: "Comment 2" }).click();
  await expect(page).toHaveURL(/#replay-message-2$/);
  await expect(transcriptComment).toBeVisible();
  await page.getByText("Debate transcript (2)", { exact: true }).click();
  await expect(transcriptComment).toBeHidden();
  await page.getByRole("button", { name: "Play", exact: true }).click();
  await expect(morganChart.getByText("60%", { exact: true })).toBeVisible();
  await expect(alexChart.getByText("Last update")).toBeVisible();
  await page.getByRole("slider", { name: "Replay timeline" }).press("End");
  await expect(alexChart.getByText("No probabilities recorded for this update.")).toBeVisible();
  await expect(morganChart.getByText("60%", { exact: true })).toBeVisible();
  await page.getByRole("slider", { name: "Replay timeline" }).press("Home");
  await expect(morganChart.getByText("Awaiting first update")).toBeVisible();
  await expect(alexChart.getByText("You", { exact: true })).toBeVisible();

  await page.getByRole("button", { name: "Back to results" }).click();
  await expect(page.getByText("Players win")).toBeVisible();
  await page.getByRole("button", { name: "Replay round" }).click();
  await page.getByRole("button", { name: "New round" }).last().click();
  await expect(page.getByRole("heading", { name: /llmposter/ })).toBeVisible();
  await page.getByLabel("Your name").fill("You");
  await page.getByRole("button", { name: /^Start/ }).click();
  await expect.poll(() => createCount).toBe(2);
});
