from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence
from typing import Any

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def create_openrouter_client() -> Any:
    from langfuse.openai import AsyncOpenAI

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is missing. Add it to .env.")

    return AsyncOpenAI(
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        default_headers={
            "HTTP-Referer": os.getenv(
                "OPENROUTER_SITE_URL", "http://localhost/recall-first-swarm"
            ),
            "X-Title": os.getenv("OPENROUTER_APP_NAME", "Recall First Swarm"),
        },
    )


async def chat_completion(
    client: Any,
    *,
    model: str,
    messages: Sequence[dict[str, str]],
    name: str,
    metadata: dict[str, Any] | None = None,
    response_format: dict[str, str] | None = None,
    max_tokens: int = 500,
    temperature: float = 0,
) -> Any:
    max_retries = int(os.getenv("OPENROUTER_MAX_RETRIES", "4"))
    attempt = 0

    while True:
        try:
            request = {
                "model": model,
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "extra_body": {"usage": {"include": True}},
            }
            if response_format is not None:
                request["response_format"] = response_format

            return await client.chat.completions.create(
                **request,
            )
        except Exception as error:
            if attempt >= max_retries or not _is_retryable(error):
                raise
            attempt += 1
            await asyncio.sleep(_retry_delay_seconds(error, attempt))


def _is_retryable(error: Exception) -> bool:
    status = _status_code(error)
    return status in {408, 409, 429} or (isinstance(status, int) and 500 <= status < 600)


def _retry_delay_seconds(error: Exception, attempt: int) -> float:
    retry_after = _get_retry_after(error)
    if retry_after is not None:
        return retry_after

    status = _status_code(error)
    if status == 429:
        return float(os.getenv("OPENROUTER_429_BACKOFF_MS", "65000")) / 1000

    return min(2**attempt, 10)


def _status_code(error: Exception) -> int | None:
    for attr in ("status_code", "status", "code"):
        value = getattr(error, attr, None)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)

    response = getattr(error, "response", None)
    value = getattr(response, "status_code", None)
    if isinstance(value, int):
        return value

    message = str(error)
    if "429" in message:
        return 429
    if "408" in message:
        return 408
    return None


def _get_retry_after(error: Exception) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or getattr(error, "headers", None)
    if not headers:
        return None

    value = headers.get("retry-after") if hasattr(headers, "get") else None
    if value is None:
        return None

    try:
        return max(0.0, float(value))
    except ValueError:
        return None
