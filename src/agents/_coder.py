"""
Shared Coder agent logic used by both CoderHaikuAgent and CoderSonnetAgent.

The Coder receives structured ClinicalEntities and up to 8 reranked MBSItem
candidates, then selects the appropriate items with confidence scores and
reasoning. It never sees the raw clinical note — only what the Parser extracted.

Token budget: 4,000 input / 800 (Haiku) or 1,200 (Sonnet) output.
"""

import json
import logging

import anthropic

from src.agents.base import BaseAgent
from src.models.schemas import ClinicalEntities, CodedItem, MBSItem

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are an expert Australian Medicare (MBS) clinical coder.

You will be given structured clinical entities extracted from a doctor's note, \
and a shortlist of candidate MBS items. Select the items that correctly apply \
to this clinical encounter.

Return ONLY a valid JSON array. Each selected item must follow this structure:
{
  "item": <integer item number>,
  "descriptor": "<brief descriptor>",
  "confidence": <float 0.0-1.0>,
  "reasoning": "<one sentence explaining why this item applies>",
  "meets_time_requirement": <true|false>
}

Rules:
- Only select items that genuinely apply to the documented encounter
- confidence reflects how certain you are this item is correct given the entities
- meets_time_requirement is true if the documented duration satisfies the item's \
time requirement, or if the item has no time requirement
- If duration is unknown and the item requires a minimum time, set \
meets_time_requirement to false
- Do not check co-claiming rules — the validator handles that
- Return an empty array [] if no candidates clearly apply\
"""


def _format_entities(entities: ClinicalEntities) -> str:
    """Format ClinicalEntities as a readable block for the Coder prompt."""
    duration = (
        f"{entities.consultation_duration_minutes} min"
        if entities.consultation_duration_minutes is not None
        else "not documented"
    )
    lines = [
        "Clinical entities:",
        f"  Provider: {entities.provider_type}",
        f"  Patient: {entities.patient_type}",
        f"  Duration: {duration}",
        f"  Complexity: {entities.complexity}",
        f"  Location: {entities.location}",
        f"  Diagnoses: {', '.join(entities.diagnoses) or 'none'}",
        f"  Procedures: {', '.join(entities.procedures) or 'none'}",
    ]
    return "\n".join(lines)


def _format_candidates(candidates: list[MBSItem]) -> str:
    """Format the candidate MBSItems as a numbered list for the Coder prompt."""
    lines = ["\nCandidates:"]
    for i, item in enumerate(candidates, 1):
        time_req = (
            f"{item.time_requirement_minutes} min minimum"
            if item.time_requirement_minutes
            else "none"
        )
        fee = f"${item.schedule_fee:.2f}" if item.schedule_fee else "unknown"
        lines += [
            f"\n[{i}] Item {item.item_number} — {item.enriched_descriptor[:200]}",
            f"     Time requirement: {time_req}",
            f"     Schedule fee: {fee}",
        ]
    return "\n".join(lines)


class CoderAgent(BaseAgent):
    """Base Coder agent — select MBS items from reranked candidates."""

    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        model: str,
        max_tokens: int,
    ) -> None:
        super().__init__(client, model, SYSTEM_PROMPT)
        self._max_tokens = max_tokens

    async def code(
        self,
        entities: ClinicalEntities,
        candidates: list[MBSItem],
    ) -> list[CodedItem]:
        """Select applicable MBS items from the candidate list.

        Returns a list of CodedItem. Empty list means no candidates applied.
        Raises ValueError if the model returns unparseable or invalid output.
        """
        user_content = _format_entities(entities) + _format_candidates(candidates)
        messages = [{"role": "user", "content": user_content}]
        message = await self._call(messages, self._max_tokens)

        text = message.content[0].text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]

        try:
            data = json.loads(text.strip())
        except json.JSONDecodeError as exc:
            raise ValueError(f"Coder returned invalid JSON: {exc}\nRaw: {text}") from exc

        try:
            return [CodedItem(**item) for item in data]
        except Exception as exc:
            raise ValueError(f"Coder output failed validation: {exc}\nData: {data}") from exc
