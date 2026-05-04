"""Anthropic prompt-caching helpers.

Two interfaces:

1. `build_cached_payload(...)` and `claude_complete_cached(...)` — for direct
   POST to /v1/messages, with `cache_control: {"type": "ephemeral"}` attached
   to the system block when it exceeds the per-model minimum.

2. `CachedChatAnthropic` — Langchain wrapper that injects cache_control on the
   first system message; for use with RAGAS via LangchainLLMWrapper.

Defaults to Sonnet's 1024-token min; Haiku 4.5 needs 2048, override via arg.
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

import requests

MIN_CACHE_TOKENS_SONNET = 1024
MIN_CACHE_TOKENS_HAIKU = 2048


def _approx_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return max(1, len(text) // 4)


def build_cached_payload(
    *,
    model: str,
    system: str,
    user_prompt: str,
    max_tokens: int = 256,
    temperature: float = 0.0,
    min_cache_tokens: int = MIN_CACHE_TOKENS_SONNET,
) -> Dict[str, Any]:
    """Build a /v1/messages payload with cache_control on the system block if long enough."""
    payload: Dict[str, Any] = {
        "model": model,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "messages": [{"role": "user", "content": user_prompt}],
    }
    if _approx_tokens(system) >= min_cache_tokens:
        payload["system"] = [
            {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}},
        ]
    else:
        payload["system"] = system
    return payload


def claude_complete_cached(
    *,
    model: str,
    system: str,
    user_prompt: str,
    api_key: Optional[str] = None,
    max_tokens: int = 256,
    temperature: float = 0.0,
    min_cache_tokens: int = MIN_CACHE_TOKENS_SONNET,
    timeout: int = 60,
    retries: int = 2,
) -> Dict[str, Any]:
    """POST to /v1/messages with caching enabled. Returns parsed JSON or raises."""
    api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY missing")
    payload = build_cached_payload(
        model=model, system=system, user_prompt=user_prompt,
        max_tokens=max_tokens, temperature=temperature,
        min_cache_tokens=min_cache_tokens,
    )
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            r = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers=headers, json=payload, timeout=timeout,
            )
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last_err = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"claude_complete_cached failed: {last_err}")


def cache_hit_ratio(usage: Dict[str, Any]) -> float:
    """Given the `usage` dict from an Anthropic response, return cache_read / (cache_read + input)."""
    read = float(usage.get("cache_read_input_tokens", 0) or 0)
    fresh = float(usage.get("input_tokens", 0) or 0)
    total = read + fresh
    return (read / total) if total > 0 else 0.0


class CachedChatAnthropic:
    """Thin wrapper over `langchain_anthropic.ChatAnthropic` that injects cache_control.

    Usage with RAGAS:
        from tools.anthropic_cached_chat import CachedChatAnthropic
        from ragas.llms import LangchainLLMWrapper
        llm = LangchainLLMWrapper(CachedChatAnthropic(model="claude-sonnet-4-6"))

    The wrapper rewrites long string-content system messages into a list with
    cache_control before delegating to the underlying ChatAnthropic.invoke.
    """

    def __init__(self, *, model: str, temperature: float = 0.0, max_tokens: int = 1024,
                 min_cache_tokens: int = MIN_CACHE_TOKENS_SONNET):
        from langchain_anthropic import ChatAnthropic
        self._chat = ChatAnthropic(
            model=model, temperature=temperature, max_tokens=max_tokens,
            extra_headers={"anthropic-beta": "prompt-caching-2024-07-31"},
        )
        self.model = model
        self.min_cache_tokens = min_cache_tokens

    def _annotate_system_messages(self, messages):
        """Convert a long string-content system message into a list with cache_control."""
        out = []
        for m in messages:
            if (
                getattr(m, "type", None) == "system"
                and isinstance(getattr(m, "content", None), str)
                and _approx_tokens(m.content) >= self.min_cache_tokens
            ):
                m = m.model_copy(update={
                    "content": [
                        {"type": "text", "text": m.content,
                         "cache_control": {"type": "ephemeral"}},
                    ],
                })
            out.append(m)
        return out

    def invoke(self, messages, **kwargs):
        return self._chat.invoke(self._annotate_system_messages(messages), **kwargs)

    async def ainvoke(self, messages, **kwargs):
        return await self._chat.ainvoke(self._annotate_system_messages(messages), **kwargs)

    def __getattr__(self, name):
        # Delegate anything else to the underlying ChatAnthropic.
        return getattr(self._chat, name)
