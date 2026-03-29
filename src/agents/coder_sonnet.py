"""Sonnet Coder — escalation coding agent."""

import anthropic

from src.agents._coder import CoderAgent

MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 1200


class CoderSonnetAgent(CoderAgent):
    """Escalation coder using Sonnet. Only runs when Haiku returns confidence < 0.9.

    Uses the same candidates and entities as the Haiku pass — no extra retrieval.
    """

    def __init__(self, client: anthropic.AsyncAnthropic) -> None:
        super().__init__(client, MODEL, MAX_TOKENS)
