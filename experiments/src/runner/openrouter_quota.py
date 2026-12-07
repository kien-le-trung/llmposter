"""Serial, checkpointed OpenRouter request accounting for the clue experiment."""

import asyncio
from datetime import UTC, datetime
import json
import re
from time import time

import httpx

from app.services.agents.inference import InferenceServiceError, _retry_after_seconds

API = "https://openrouter.ai/api/v1"
FREE_ROUTER_MODEL = "openrouter/free"
GLM_MODEL = "z-ai/glm-5.3"
INTERVAL_SECONDS = 4.1
RESERVE = 50
RETRIES_PER_GAME = 6


class QuotaPaused(InferenceServiceError):
    pass


class OpenRouterClient(httpx.AsyncClient):
    def __init__(self, checkpoint, persist, *, clock=time, sleep=asyncio.sleep, trace=None, **kwargs):
        super().__init__(**kwargs)
        self.checkpoint = checkpoint
        self.persist = persist
        self.clock, self.sleep = clock, sleep
        self.trace = trace or (lambda _message: None)
        self.lock = asyncio.Lock()
        self.game = None
        self.remaining = 0
        self.pause_reason = None

    async def allow_pair(self, required):
        if self.checkpoint["model"] == GLM_MODEL:
            return self.checkpoint["total_attempts"] + required <= self.checkpoint["request_cap"]
        await self.refresh_allowance()
        self.trace(f"Daily requests remaining: {self.remaining}. Need {RESERVE + required} including reserve.")
        return self.remaining >= RESERVE + required

    async def refresh_allowance(self):
        response = await self.get(f"{API}/key")
        response.raise_for_status()
        reported = response.json()["data"]["free_model_daily_requests"]["remaining"]
        if type(reported) is not int or reported < 0:
            raise ValueError("OpenRouter did not return a valid free-model daily allowance.")
        today = datetime.fromtimestamp(self.clock(), UTC).date().isoformat()
        allowance = self.checkpoint.get("allowance", {})
        self.remaining = min(allowance["remaining"], reported) if allowance.get("day") == today else reported
        self.checkpoint["allowance"] = {"day": today, "remaining": self.remaining}
        self.persist()
        return self.remaining

    async def post(self, url, **kwargs):
        if str(url) != f"{API}/chat/completions" or self.game is None:
            raise RuntimeError("An OpenRouter model request must belong to an active game.")
        body = kwargs["json"]
        if body["model"] != self.checkpoint["model"] or body["model"] not in (FREE_ROUTER_MODEL, GLM_MODEL):
            raise RuntimeError("The experiment must use its configured OpenRouter model.")
        glm = body["model"] == GLM_MODEL
        prompt = body["messages"][-1]["content"]
        if "GAME_CONTEXT:\n" in prompt and '"title":"DiscussionVote"' in prompt:
            context, _ = json.JSONDecoder().raw_decode(prompt.split("GAME_CONTEXT:\n", 1)[1])
            phase, agent_id = "vote", context["your_id"]
        elif '"title":"ClueDecision"' in prompt:
            phase, agent_id = "clue", json.loads(prompt.splitlines()[1])["your_id"]
        else:
            phase, agent_id = "guess", None
        if glm:
            name, field = {"clue": ("ClueDecision", "clue"), "vote": ("DiscussionVote", "target_id"),
                           "guess": ("SecretGuess", "guess")}[phase]
            value = {"type": "string"}
            if phase == "vote":
                value["enum"] = [player["id"] for player in context["players"] if player["id"] != agent_id]
            body.update(
                max_tokens=2048,
                reasoning={"effort": "low"},
                provider={"require_parameters": True},
                response_format={"type": "json_schema", "json_schema": {
                    "name": name, "strict": True, "schema": {
                        "type": "object", "properties": {field: value}, "required": [field],
                        "additionalProperties": False,
                    },
                }},
            )

        async with self.lock:
            if self.pause_reason:
                raise QuotaPaused(self.pause_reason)
            attempts = self.game["requests"]
            count = sum((row["phase"], row["agent_id"]) == (phase, agent_id) for row in attempts)
            if count >= (1 if phase == "guess" else 2):
                raise InferenceServiceError(f"{phase} HTTP attempt cap reached.")
            retries = len(attempts) - len({(row["phase"], row["agent_id"]) for row in attempts})
            if count and retries >= RETRIES_PER_GAME:
                raise InferenceServiceError("Game retry budget exhausted.")
            free_smoke = self.game["smoke"] and not glm
            maximum = 14 if free_smoke else 15
            if len(attempts) >= maximum or (phase == "guess" and free_smoke):
                raise InferenceServiceError("Game HTTP request cap reached.")
            if self.checkpoint["total_attempts"] >= self.checkpoint["request_cap"]:
                raise InferenceServiceError("Run HTTP request cap reached.")
            if not glm and self.remaining <= RESERVE:
                self.pause_reason = "Free-model quota reserve reached."
                raise QuotaPaused(self.pause_reason)

            next_at = max(
                self.checkpoint.get("last_attempt_at", 0) + (0 if glm else INTERVAL_SECONDS),
                self.checkpoint.get("retry_not_before", 0),
            )
            if next_at > self.clock():
                delay = next_at - self.clock()
                self.trace(f"Waiting {delay:.1f}s before {phase} request for {agent_id or 'evaluator'}.")
                await self.sleep(delay)
            now = self.clock()
            record = {"phase": phase, "agent_id": agent_id, "attempt": count + 1, "started_at": now}
            attempts.append(record)
            if phase == "clue" and self.game["smoke"]:
                role = "imposter" if agent_id == self.game["imposter_id"] else "non_imposter"
                self.game["prompts"].setdefault(role, prompt)
            self.checkpoint["last_attempt_at"] = now
            self.checkpoint["total_attempts"] += 1
            if not glm:
                self.remaining -= 1
                self.checkpoint["allowance"]["remaining"] = self.remaining
            self.persist()
            label = f"{phase} {agent_id or 'evaluator'}, attempt {count + 1}"
            self.trace(f"[{self.checkpoint['total_attempts']}/{self.checkpoint['request_cap']}] Sending {label}.")

            try:
                response = await super().post(url, **kwargs)
                record["status_code"] = response.status_code
                try:
                    data = response.json()
                    routed_model = data.get("model")
                    if glm:
                        choices = data.get("choices") or []
                        if choices:
                            record["finish_reason"] = choices[0].get("finish_reason")
                            record["assistant_content_present"] = bool(choices[0].get("message", {}).get("content"))
                        cost = (data.get("usage") or {}).get("cost")
                        if isinstance(cost, (int, float)):
                            record["cost"] = cost
                except (ValueError, AttributeError):
                    routed_model = None
                if isinstance(routed_model, str):
                    record["routed_model"] = routed_model
                if response.status_code == 429:
                    self._handle_rate_limit(response, record)
                elif response.status_code in (401, 402, 403):
                    self.pause_reason = f"OpenRouter blocked inference (HTTP {response.status_code})."
                    raise QuotaPaused(self.pause_reason)
                return response
            except httpx.RequestError as exc:
                record["error"] = type(exc).__name__
                raise
            finally:
                self.persist()
                status = record.get("status_code")
                details = f"HTTP {status}" if status is not None else record.get("error", "no response")
                if record.get("limit_source"):
                    details += f" ({record['limit_source']})"
                if record.get("routed_model"):
                    details += f", routed model {record['routed_model']}"
                if "retry_delay_seconds" in record:
                    details += f", retry delay {record['retry_delay_seconds']:.1f}s"
                self.trace(f"Finished {label} in {self.clock() - now:.1f}s: {details}.")

    def _handle_rate_limit(self, response, record):
        try:
            error = response.json().get("error", {})
            metadata = error.get("metadata") or {}
            source = metadata.get("limit_source", "")
            description = f"{source} {error.get('message', '')}".lower()
            if isinstance(source, str) and re.fullmatch(r"[a-z0-9_]{1,80}", source):
                record["limit_source"] = source
            headers = metadata.get("headers")
            if isinstance(headers, dict):
                for name, value in headers.items():
                    if name.lower() in ("retry-after", "x-ratelimit-reset") and isinstance(value, (str, int)):
                        response.headers.setdefault(name, str(value))
        except (ValueError, TypeError, AttributeError):
            description = ""
        if any(word in description for word in ("per_day", "per-day", "per day", "daily")):
            self.pause_reason = "OpenRouter reported an exhausted daily allowance."
            raise QuotaPaused(self.pause_reason)
        delay = _retry_after_seconds(response)
        if delay is None:
            try:
                reset = float(response.headers["X-RateLimit-Reset"])
                if reset > 10**11:
                    reset /= 1000
                delay = max(0, reset - self.clock())
            except (KeyError, ValueError):
                delay = 60
        record["retry_delay_seconds"] = delay
        self.checkpoint["retry_not_before"] = self.clock() + delay
