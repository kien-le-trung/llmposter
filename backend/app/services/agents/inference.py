import asyncio
import json
import math
import random
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.core.config import LLMConfig
from app.services.metrics import measure_stage
from app.services import latency
from uuid import uuid4

StructuredModel = TypeVar("StructuredModel", bound=BaseModel)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
DEFAULT_MAX_ATTEMPTS = 3
EMBEDDING_DIMENSIONS = 768


@dataclass(frozen=True)
class AgentConfig:
    id: str
    name: str
    role: str
    system_prompt: str
    temperature: float
    top_p: float
    max_tokens: int
    version: str


@dataclass(frozen=True)
class InferenceRequest:
    prompt: str
    agent: AgentConfig
    response_schema: dict[str, Any] | None = None
    prefer_native_schema: bool = False


@dataclass(frozen=True)
class InferenceResult:
    text: str
    inference_mode: str


class InferenceServiceError(Exception):
    """Raised when the model inference service cannot return a usable response."""


def _strict_wire_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Keep the provider-portable shape. Pydantic still enforces local field bounds."""
    result = {key: schema[key] for key in ("type", "$ref", "enum", "const", "description") if key in schema}
    for key in ("$defs", "properties"):
        if key in schema:
            result[key] = {name: _strict_wire_schema(value) for name, value in schema[key].items()}
    if result.get("type") == "object":
        result["required"] = list(result["properties"])
        result["additionalProperties"] = False
    if "anyOf" in schema:
        result["anyOf"] = [_strict_wire_schema(choice) for choice in schema["anyOf"]]
    if "items" in schema:
        result["items"] = _strict_wire_schema(schema["items"])
    return result


class InferenceClient:
    def __init__(self, settings, max_concurrent_requests: int | None = None, *, http_client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self.llm_config = settings.llm_config
        limit = max_concurrent_requests or self.llm_config.max_concurrent_requests
        if limit is None:
            limit = 1 if "localhost:8888" in self.llm_config.chat_url else 100
        self._semaphore = asyncio.Semaphore(limit)
        self._limit = limit
        self._http_client = http_client

    def _uses_native_schema(self, request: InferenceRequest) -> bool:
        return (request.prefer_native_schema and self.settings.openrouter_strict_gameplay_schema_enabled
                and self.llm_config.provider == "openrouter" and self.settings.inference_mode == "remote")

    def require_transport(self):
        if self._http_client is None:
            raise InferenceServiceError("Remote inference requires an injected HTTP client")
        return self._http_client

    async def embed(self, texts: list[str]) -> list[list[float]]:
        key = self.settings.gemini_api_key
        api_key = key.get_secret_value() if key is not None else ""
        if not api_key:
            raise InferenceServiceError("GEMINI_API_KEY is not configured")
        model = f"models/{self.settings.embedding_model_name}"
        url = f"{self.settings.embedding_model_server_url.rstrip('/')}/{model}:batchEmbedContents"
        payload = {"requests": [
            {
                "model": model,
                "taskType": "SEMANTIC_SIMILARITY",
                "outputDimensionality": EMBEDDING_DIMENSIONS,
                "content": {"parts": [{"text": text}]},
            }
            for text in texts
        ]}
        try:
            response = await self.require_transport().post(
                url, headers={"x-goog-api-key": api_key}, json=payload,
            )
            response.raise_for_status()
            vectors = [[float(value) for value in item["values"]]
                       for item in response.json()["embeddings"]]
            if len(vectors) != len(texts) or any(
                len(vector) != EMBEDDING_DIMENSIONS
                or not all(math.isfinite(value) for value in vector)
                or not any(vector)
                for vector in vectors
            ):
                raise ValueError("Invalid embedding vectors")
            return vectors
        except (httpx.HTTPError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise InferenceServiceError("Embedding request failed") from exc

    async def generate(self, request: InferenceRequest) -> InferenceResult:
        if self.settings.inference_mode == "fake":
            return self._fake_generate(request)

        return await self._generate_with_config(request, self.llm_config)

    async def _generate_with_config(
        self, request: InferenceRequest, llm_config: LLMConfig,
    ) -> InferenceResult:
        headers = {"Content-Type": "application/json"}
        if llm_config.api_key_env is not None:
            api_key = self.settings.get_env_value(llm_config.api_key_env)
            if not api_key:
                raise InferenceServiceError(
                    f"{llm_config.api_key_env} is not configured"
                )
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "messages": [
                {"role": "system", "content": request.agent.system_prompt},
                {"role": "user", "content": request.prompt},
            ],
            "temperature": (
                request.agent.temperature
            ),
            "top_p": (
                request.agent.top_p
            ),
            "max_tokens": self._resolve_max_tokens(request, llm_config),
            "model": llm_config.model,
        }
        if request.response_schema is not None and self._uses_native_schema(request):
            payload["provider"] = {"require_parameters": True}
            payload["response_format"] = {"type": "json_schema", "json_schema": {
                "name": request.response_schema["title"], "strict": True,
                "schema": _strict_wire_schema(request.response_schema),
            }}

        last_error: Exception | None = None
        for attempt in range(1, DEFAULT_MAX_ATTEMPTS + 1):
            retry_reason = "unknown"
            request_id = str(uuid4())
            try:
                client = self.require_transport()
                with measure_stage(
                    "model_http",
                    {
                        "model": llm_config.model,
                        "agent": request.agent.id,
                        "attempt": str(attempt),
                    },
                ):
                    with latency.scope(request_id=request_id, attempt=attempt,
                                       model=llm_config.model, provider=llm_config.provider,
                                       agent_id=request.agent.id, client_limit=self._limit,
                                       prompt_characters=len(request.prompt)):
                        async with latency.acquire(self._semaphore, "client_semaphore_wait"):
                            with latency.span("provider_http") as timing:
                                response = await client.post(
                                    url=llm_config.chat_url, headers=headers, json=payload,
                                )
                                status_code = getattr(response, "status_code", None)
                                timing["status_code"] = status_code
                                timing["outcome"] = (
                                    "http_error" if isinstance(status_code, int) and status_code >= 400
                                    else "ok"
                                )
                response.raise_for_status()
                with measure_stage("model_response_parse"):
                    data = response.json()
                    if isinstance(data, dict):
                        usage = data.get("usage") or {}
                        token_usage = {
                            key: value for key, value in usage.items()
                            if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
                            and isinstance(value, int)
                        } if isinstance(usage, dict) else {}
                        latency.emit("provider_usage", request_id=request_id, attempt=attempt,
                                     model=llm_config.model, provider=llm_config.provider,
                                     routed_provider=data.get("provider"),
                                     response_model=data.get("model"),
                                     **token_usage)

                choice = data["choices"][0]
                text = choice["message"].get("content")
                if not isinstance(text, str) or not text.strip():
                    finish_reason = choice.get("finish_reason", "unknown")
                    raise InferenceServiceError(
                        "Model provider returned empty assistant content "
                        f"(finish_reason={finish_reason})"
                    )
                return InferenceResult(
                    text=text,
                    inference_mode=llm_config.provider,
                )
            except httpx.TimeoutException as exc:
                last_error = exc
                retry_reason = "timeout"
            except httpx.RequestError as exc:
                last_error = exc
                retry_reason = "request_error"
            except ValueError as exc:
                last_error = exc
                retry_reason = "invalid_json"
            except (TypeError, AttributeError) as exc:
                last_error = exc
                retry_reason = "unexpected_response"
            except KeyError as exc:
                last_error = exc
                retry_reason = "unexpected_response"
            except IndexError as exc:
                last_error = exc
                retry_reason = "missing_choice"
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in RETRYABLE_STATUS_CODES:
                    # Permanent HTTP failure: fail immediately.
                    raise InferenceServiceError(
                        f"Model provider returned HTTP {exc.response.status_code}"
                    ) from exc
                last_error = exc
                retry_reason = f"http_{exc.response.status_code}"

            if attempt < DEFAULT_MAX_ATTEMPTS:
                delay = _retry_delay(attempt)

                # If there's Retry-After from remote server, prioritize it
                if isinstance(last_error, httpx.HTTPStatusError):
                    retry_after = _retry_after_seconds(last_error.response)
                    if retry_after is not None:
                        delay = retry_after

                delay = min(delay, 10.0)
                with measure_stage(
                    "model_retry_backoff",
                    {
                        "model": llm_config.model,
                        "agent": request.agent.id,
                        "failed_attempt": str(attempt),
                        "next_attempt": str(attempt + 1),
                        "reason": retry_reason,
                        "delay_seconds": f"{delay:.3f}",
                    },
                ):
                    with latency.span("retry_backoff", attempt=attempt,
                                      request_id=request_id, model=llm_config.model,
                                      provider=llm_config.provider, agent_id=request.agent.id,
                                      reason=retry_reason, delay_ms=delay * 1000):
                        await asyncio.sleep(delay)

        if isinstance(last_error, httpx.TimeoutException):
            raise InferenceServiceError(
                f"Model provider request timed out after {DEFAULT_MAX_ATTEMPTS} attempts"
            ) from last_error

        if isinstance(last_error, httpx.RequestError):
            raise InferenceServiceError(
                f"Model provider was unavailable after {DEFAULT_MAX_ATTEMPTS} attempts"
            ) from last_error

        if isinstance(last_error, httpx.HTTPStatusError):
            raise InferenceServiceError(
                f"Model provider returned HTTP "
                f"{last_error.response.status_code} after {DEFAULT_MAX_ATTEMPTS} attempts"
            ) from last_error

        raise InferenceServiceError(
            f"Model provider returned an invalid response after {DEFAULT_MAX_ATTEMPTS} attempts"
        ) from last_error


    async def generate_structured(
        self,
        request: InferenceRequest,
        response_model: type[StructuredModel],
        max_attempts: int = 3,
        validate: Callable[[StructuredModel], None] | None = None,
    ) -> tuple[StructuredModel, InferenceResult]:
        response_schema = request.response_schema if request.response_schema is not None else response_model.model_json_schema()
        native_schema = self._uses_native_schema(request)
        prompt = request.prompt if native_schema else self._build_structured_prompt(request.prompt, response_schema)
        last_error = "unknown validation error"

        with measure_stage(
            "structured_generation",
            {"model": request.agent.id, "max_attempts": str(max_attempts)},
        ):
            for attempt in range(max_attempts):
                retry_prompt = prompt
                if attempt > 0:
                    retry_prompt = (
                        f"{prompt}\n\n"
                        "Previous output failed schema validation. "
                        f"Reason: {last_error}. Return valid JSON only."
                    )

                with measure_stage("structured_attempt", {"attempt": str(attempt + 1)}):
                    try:
                        structured_request = InferenceRequest(
                            prompt=retry_prompt,
                            agent=request.agent,
                            response_schema=response_schema,
                            prefer_native_schema=request.prefer_native_schema,
                        )
                        with latency.scope(structured_attempt=attempt + 1):
                            result = await self.generate(structured_request)
                    except InferenceServiceError as exc:
                        if "empty assistant content" not in str(exc):
                            raise
                        latency.emit("validation_retry", structured_attempt=attempt + 1,
                                     reason="empty_content")
                        last_error = str(exc)
                        continue

                validation_reason = "invalid_json"
                try:
                    with measure_stage("schema_validation", {"attempt": str(attempt + 1)}), latency.span(
                        "schema_validation", structured_attempt=attempt + 1,
                    ):
                        json_text = result.text if native_schema else _extract_json_object(result.text)
                        validation_reason = "schema_validation"
                        structured_response = response_model.model_validate_json(json_text)
                        validation_reason = "domain_validation"
                        if validate is not None:
                            validate(structured_response)
                    return structured_response, result
                except (ValueError, ValidationError) as exc:
                    if isinstance(exc, ValidationError) and any(
                        error["type"] == "json_invalid" for error in exc.errors(include_input=False)
                    ):
                        validation_reason = "invalid_json"
                    latency.emit("validation_retry", structured_attempt=attempt + 1,
                                 reason=validation_reason)
                    last_error = str(exc)

        raise InferenceServiceError(
            f"Model returned invalid structured output after {max_attempts} attempts"
        )

    def _fake_generate(self, request: InferenceRequest) -> InferenceResult:
        if request.response_schema is not None:
            properties = request.response_schema.get("properties", {})
            if "clue" in properties:
                return InferenceResult(
                    text=json.dumps({"clue": "fake clue"}),
                    inference_mode="fake",
                )

            if "replies" in properties and "memory" in properties:
                context, _ = json.JSONDecoder().raw_decode(
                    request.prompt.split("GAME_CONTEXT:\n", 1)[1]
                )
                sources = context["new_messages"][::-1] + context["recent_messages"][::-1] + context["clues"]
                source = next((entry for entry in sources if entry["player_id"] != context["your_id"]), None)
                replies = []
                if source is not None and not context["must_stay_silent"]:
                    replies.append({"recipient_player_id": source["player_id"],
                                    "text": "Could you explain how your clue fits?",
                                    "reply_to": source["source_key"]})
                output = {"own_clue_comment": None, "replies": replies,
                          "memory": {"summary": "", "observations": [], "suspicions": [], "questions": []}}
                if "probabilities" in properties:
                    eligible = [p["id"] for p in context["players"] if p["id"] != context["your_id"]]
                    output["probabilities"] = {player_id: float(index == 0) for index, player_id in enumerate(eligible)}
                return InferenceResult(
                    text=json.dumps(output),
                    inference_mode="fake",
                )

            if "target_id" in properties or "probabilities" in properties:
                context, _ = json.JSONDecoder().raw_decode(
                    request.prompt.split("GAME_CONTEXT:\n", 1)[1]
                )
                eligible = [p["id"] for p in context["players"] if p["id"] != context["your_id"]]
                target = eligible[0]
                ballot = ({"probabilities": {player_id: float(player_id == target) for player_id in eligible}}
                          if "probabilities" in properties else {"target_id": target})
                return InferenceResult(text=json.dumps(ballot), inference_mode="fake")

        return InferenceResult(
            text=(
                f"{request.agent.name} received: {request.prompt} "
                "This is fake inference output from the backend boundary."
            ),
            inference_mode="fake",
        )

    def _build_structured_prompt(self, prompt: str, response_schema: dict[str, Any]) -> str:
        return (
            f"{prompt}\n\n"
            "Return valid JSON only. Do not include markdown or explanation.\n"
            "JSON schema:\n"
            f"{json.dumps(response_schema, separators=(',', ':'))}"
        )

    def _resolve_max_tokens(
        self, request: InferenceRequest, llm_config: LLMConfig,
    ) -> int:
        if request.response_schema is None:
            return max(
                request.agent.max_tokens,
                llm_config.min_max_tokens,
            )

        return max(
            request.agent.max_tokens,
            llm_config.min_max_tokens,
            llm_config.structured_max_tokens,
        )

def _retry_delay(attempt: int) -> float:
    base_delay = 0.5 * (2 ** (attempt - 1))
    jitter = random.uniform(0.0, 0.25)
    return base_delay + jitter


def _retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if value is None:
        return None

    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _extract_json_object(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()

    start_index = stripped.find("{")
    end_index = stripped.rfind("}")
    if start_index == -1 or end_index == -1 or end_index < start_index:
        raise ValueError("No JSON object found")

    return stripped[start_index : end_index + 1]
