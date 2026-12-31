import asyncio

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
