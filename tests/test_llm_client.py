import asyncio
import json

import httpx

from app.services.llm import Message, OpenAIChat


def test_hosted_chat_retries_rate_limits_then_answers():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "0"})
        if len(calls) == 2:
            return httpx.Response(503, headers={"retry-after": "0"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "B", "reasoning": "R = u^2 sin 2θ / g"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3},
            },
        )

    async def run():
        async with httpx.AsyncClient(base_url="http://x", transport=httpx.MockTransport(handler)) as client:
            return await OpenAIChat(client, "k").chat("m", [Message("user", "q")])

    result = asyncio.run(run())
    assert len(calls) == 3
    assert result.content == "B"
    assert result.thinking.startswith("R =")


def test_hosted_chat_repairs_tool_use_failed_and_names_the_serving_provider():
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            return httpx.Response(400, json={"error": {"code": "tool_use_failed"}})
        return httpx.Response(
            200,
            headers={
                "x-litellm-model-name": "openai/@cf/openai/gpt-oss-120b",
                "x-litellm-model-api-base": "https://api.cloudflare.com/client/v4/accounts/x/ai/v1",
            },
            json={"choices": [{"message": {"content": "C"}, "finish_reason": "stop"}], "usage": {}},
        )

    async def run():
        async with httpx.AsyncClient(base_url="http://x", transport=httpx.MockTransport(handler)) as client:
            return await OpenAIChat(client, "k").chat("gpt-oss-120b", [Message("user", "q")])

    result = asyncio.run(run())
    assert len(bodies) == 2
    assert bodies[1]["messages"][-1]["role"] == "system"
    assert result.content == "C"
    assert result.served == "cloudflare:openai/gpt-oss-120b"
