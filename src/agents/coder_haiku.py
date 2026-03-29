"""Haiku Coder — fast first-pass coding agent."""

import anthropic

from src.agents._coder import CoderAgent

MODEL = "claude-haiku-4-5-20251001"
MAX_TOKENS = 800


class CoderHaikuAgent(CoderAgent):
    """Fast coder using Haiku. Runs on every job.

    If any returned item has confidence < 0.9, the worker escalates to Sonnet.
    """

    def __init__(self, client: anthropic.AsyncAnthropic) -> None:
        super().__init__(client, MODEL, MAX_TOKENS)
