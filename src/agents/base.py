"""
BaseAgent: shared async API call logic for all agents.

Provides retry with exponential backoff and system prompt caching.
Subclasses call _call() and get back a Message — they never touch the
Anthropic client directly.

Design constraints (from CLAUDE.md):
- Use AsyncAnthropic — all agents run inside async workers
- System prompt is cached with cache_control: ephemeral — paid once, not per call
- Agents never persist anything — returning results is the worker's job
- Max 5 tools per agent
"""

import asyncio
import logging
import random

import anthropic

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
BASE_DELAY = 1.0   # seconds before first retry
MAX_DELAY = 30.0   # cap on backoff


class BaseAgent:
    """Base class for all coding agents.

    Handles retry/backoff and system prompt caching. Subclasses implement
    their own call() method using _call() as the transport layer.
    """

    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        model: str,
        system_prompt: str,
    ) -> None:
        self._client = client
        self._model = model
        # Wrap system prompt in a cached block — the largest fixed cost per call
        self._system: list[dict] = [{
            "type": "text",
            "text": system_prompt,
            "cache_control": {"type": "ephemeral"},
        }]
        # Token counts from the most recent _call() — read by the worker for audit logging.
        # Safe only when ARQ max_jobs=1 (one job at a time per worker process).
        self.last_input_tokens: int = 0
        self.last_output_tokens: int = 0

    async def _call(
        self,
        messages: list[dict],
        max_tokens: int,
    ) -> anthropic.types.Message:
        """Make an API call with exponential backoff on rate limit and server errors.

        Retries up to MAX_RETRIES times on RateLimitError or InternalServerError.
        All other exceptions propagate immediately.
        """
        delay = BASE_DELAY
        for attempt in range(MAX_RETRIES):
            try:
                message = await self._client.messages.create(
                    model=self._model,
                    system=self._system,
                    messages=messages,
                    max_tokens=max_tokens,
                )
                self.last_input_tokens = message.usage.input_tokens
                self.last_output_tokens = message.usage.output_tokens
                logger.debug(
                    "%s — tokens in: %d, out: %d",
                    self.__class__.__name__,
                    message.usage.input_tokens,
                    message.usage.output_tokens,
                )
                return message

            except (anthropic.RateLimitError, anthropic.InternalServerError) as exc:
                if attempt == MAX_RETRIES - 1:
                    raise
                # Add jitter to avoid thundering herd when multiple workers retry together
                jitter = random.uniform(0, delay * 0.2)
                wait = min(delay + jitter, MAX_DELAY)
                logger.warning(
                    "%s — %s, retrying in %.1fs (attempt %d/%d)",
                    self.__class__.__name__,
                    type(exc).__name__,
                    wait,
                    attempt + 1,
                    MAX_RETRIES,
                )
                await asyncio.sleep(wait)
                delay *= 2

        # Unreachable — loop always raises or returns, but satisfies type checker
        raise RuntimeError("retry loop exhausted without returning or raising")
