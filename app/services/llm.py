"""Model gateway clients.

Agents depend on the `LLM` protocol only. `OllamaChat` is what runs locally; `OpenAIChat` speaks the
OpenAI chat-completions dialect, which is what a LiteLLM proxy (and most cloud providers) expose, so
swapping a local model for a hosted one per agent is a settings change.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from app.core.errors import DependencyError, ProviderUnavailableError
from app.core.telemetry import tracer

_tracer = tracer(__name__)


@dataclass
class Message:
    role: str  # system | user | assistant | tool
    content: str
    images: list[bytes] = field(default_factory=list)
    tool_name: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatResult:
    model: str
    content: str
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    truncated: bool = False
    # provider/model that actually answered (a gateway may fall back to another provider)
    served: str = ""

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLM(Protocol):
    async def chat(
        self,
        model: str,
        messages: Sequence[Message],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        think: bool = False,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        prefill: str | None = None,
    ) -> ChatResult: ...


def _record(span: Any, result: ChatResult) -> None:
    span.set_attribute("llm.model", result.model)
    span.set_attribute("llm.prompt_tokens", result.prompt_tokens)
    span.set_attribute("llm.completion_tokens", result.completion_tokens)
    span.set_attribute("llm.truncated", result.truncated)


NO_THINK = "<think>\n\n</think>\n\n"


class OllamaChat:
    def __init__(self, client: httpx.AsyncClient, num_ctx: int = 16384) -> None:
        self._client = client
        self._num_ctx = num_ctx

    @staticmethod
    def _message(m: Message) -> dict[str, Any]:
        out: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.images:
            out["images"] = [base64.b64encode(i).decode() for i in m.images]
        if m.tool_name:
            out["tool_name"] = m.tool_name
        if m.tool_calls:
            out["tool_calls"] = [
                {"function": {"name": c.name, "arguments": c.arguments}} for c in m.tool_calls
            ]
        return out

    async def chat(
        self,
        model: str,
        messages: Sequence[Message],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        think: bool = False,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        prefill: str | None = None,
    ) -> ChatResult:
        """prefill: text the assistant turn starts with; the result holds only the continuation.
        An empty think block as prefill makes Qwen3 thinking models answer directly."""
        options: dict[str, Any] = {"num_ctx": self._num_ctx}
        if max_tokens:
            options["num_predict"] = max_tokens
        if temperature is not None:
            options["temperature"] = temperature
        body: dict[str, Any] = {
            "model": model,
            "messages": [self._message(m) for m in messages]
            + ([{"role": "assistant", "content": prefill}] if prefill else []),
            "stream": False,
            "think": think,
            "options": options,
        }
        if tools:
            body["tools"] = list(tools)
        if json_schema:
            body["format"] = json_schema
        started = time.perf_counter()
        with _tracer.start_as_current_span("llm.chat") as span:
            try:
                r = await self._client.post("/api/chat", json=body)
                r.raise_for_status()
            except httpx.HTTPError as exc:
                raise DependencyError(f"ollama chat ({model}) failed: {exc!r}") from exc
            data = r.json()
            msg = data.get("message", {})
            result = ChatResult(
                model=model,
                content=msg.get("content", "") or "",
                thinking=msg.get("thinking", "") or "",
                tool_calls=[
                    ToolCall(c["function"]["name"], _as_dict(c["function"].get("arguments")))
                    for c in msg.get("tool_calls") or []
                ],
                prompt_tokens=int(data.get("prompt_eval_count", 0)),
                completion_tokens=int(data.get("eval_count", 0)),
                seconds=round(time.perf_counter() - started, 2),
                truncated=data.get("done_reason") == "length",
                served=f"ollama:{model}",
            )
            _record(span, result)
        return result


class OpenAIChat:
    """OpenAI-compatible chat completions (LiteLLM proxy or a cloud provider).

    Free tiers rate-limit per minute and shed load, so HTTP 429 and 503 are retried after the server's
    `retry-after` (exponential backoff when it sends none).
    """

    def __init__(self, client: httpx.AsyncClient, api_key: str, max_retries: int = 8) -> None:
        self._client = client
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._max_retries = max_retries

    async def _post(self, body: dict[str, Any]) -> httpx.Response:
        for attempt in range(self._max_retries + 1):
            try:
                r = await self._client.post("/chat/completions", json=body, headers=self._headers)
            except (httpx.ConnectError, httpx.RemoteProtocolError):  # dropped connection: transient
                if attempt >= 2:
                    raise
                await asyncio.sleep(2.0 * 2**attempt)
                continue
            if r.status_code not in (429, 503) or attempt == self._max_retries:
                return r
            try:
                wait = float(r.headers.get("retry-after", ""))
            except ValueError:
                wait = 2.0 * 2**attempt
            await asyncio.sleep(min(max(wait, 1.0), 60.0))
        return r

    async def _post_repaired(self, body: dict[str, Any]) -> httpx.Response:
        """Groq rejects malformed tool calls with 400 tool_use_failed: gpt-oss calls its built-in python
        tool even when no tools are offered, or sends non-JSON arguments. One retry with a note fixes it."""
        r = await self._post(body)
        if r.status_code == 400 and "tool_use_failed" in r.text:
            note = (
                "Tools take a JSON object of arguments; call them with valid JSON or reply in plain text."
                if body.get("tools")
                else "No tools are available in this step. Reply in plain text only."
            )
            messages = [*body["messages"], {"role": "system", "content": note}]
            r = await self._post({**body, "messages": messages})
        return r

    @staticmethod
    def _message(m: Message) -> dict[str, Any]:
        if m.role == "tool":
            return {"role": "tool", "content": m.content, "tool_call_id": m.tool_name or "tool"}
        if m.images:
            parts: list[dict[str, Any]] = [{"type": "text", "text": m.content}]
            for img in m.images:
                url = "data:image/jpeg;base64," + base64.b64encode(img).decode()
                parts.append({"type": "image_url", "image_url": {"url": url}})
            return {"role": m.role, "content": parts}
        out: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.tool_calls:
            out["tool_calls"] = [
                {
                    "id": c.name,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in m.tool_calls
            ]
        return out

    async def chat(
        self,
        model: str,
        messages: Sequence[Message],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        think: bool = False,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        prefill: str | None = None,
    ) -> ChatResult:
        # Hosted APIs generally reject assistant prefill; reasoning is controlled with reasoning_effort.
        body: dict[str, Any] = {"model": model, "messages": [self._message(m) for m in messages]}
        if tools:
            body["tools"] = list(tools)
        if max_tokens:
            body["max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        if json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "out", "schema": json_schema},
            }
        if think:
            body["reasoning_effort"] = "medium"
        started = time.perf_counter()
        with _tracer.start_as_current_span("llm.chat") as span:
            try:
                r = await self._post_repaired(body)
            except httpx.HTTPError as exc:
                raise ProviderUnavailableError(f"chat completion ({model}) failed: {exc!r}") from exc
            if r.is_error:
                # The provider's error body says why (bad schema, too many tokens, daily cap); keep it.
                outage = r.status_code == 429 or r.status_code >= 500
                why = f"chat completion ({model}) failed: {r.status_code} {r.text[:500]}"
                raise (ProviderUnavailableError if outage else DependencyError)(why)
            data = r.json()
            choice = data["choices"][0]
            msg = choice["message"]
            usage = data.get("usage", {})
            result = ChatResult(
                model=model,
                content=msg.get("content") or "",
                thinking=msg.get("reasoning_content") or msg.get("reasoning") or "",
                tool_calls=[
                    ToolCall(c["function"]["name"], _as_dict(c["function"].get("arguments")))
                    for c in msg.get("tool_calls") or []
                ],
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                seconds=round(time.perf_counter() - started, 2),
                truncated=choice.get("finish_reason") == "length",
                served=_served(r, data.get("model") or model),
            )
            _record(span, result)
        return result


def _served(r: httpx.Response, model: str) -> str:
    """provider/model behind the answer. A LiteLLM gateway names the deployment in x-litellm-* headers;
    a direct provider is known by its host."""
    base = r.headers.get("x-litellm-model-api-base") or str(r.request.url)
    host = httpx.URL(base).host
    provider = next((p for k, p in _PROVIDERS.items() if k in host), host)
    name = (r.headers.get("x-litellm-model-name") or model).removeprefix("openai/@cf/")
    return f"{provider}:{name.removeprefix(provider + '/')}"


_PROVIDERS = {
    "groq": "groq",
    "cloudflare": "cloudflare",
    "generativelanguage": "gemini",
    "openrouter": "openrouter",
    "localhost": "ollama",
    "host.docker.internal": "ollama",
}


def _as_dict(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str) and arguments.strip():
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}
