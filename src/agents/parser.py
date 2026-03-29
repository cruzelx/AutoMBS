"""
Parser+Router agent: extracts clinical entities and MBS categories in one Sonnet call.

Takes a raw clinical note, returns a ClinicalEntities object. Combining parsing
and routing into one call halves the input token cost vs doing them separately.

Token budget: 2,000 input / 500 output (enforced via max_tokens).
"""

import json
import logging

import anthropic

from src.agents.base import BaseAgent
from src.models.schemas import ClinicalEntities

logger = logging.getLogger(__name__)

MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 500

SYSTEM_PROMPT = """\
You are a clinical coding assistant for Australian Medicare (MBS).

Extract structured information from clinical notes and determine which MBS categories apply.

MBS Categories:
- "1" = Professional Attendances (GP and specialist consultations)
- "2" = Diagnostic Procedures and Investigations
- "3" = Therapeutic Procedures (surgical, procedural)
- "6" = Pathology Services
- "8" = Diagnostic Imaging

Return ONLY valid JSON matching this exact structure:
{
  "provider_type": "GP" | "specialist" | "hospital",
  "patient_type": "new" | "existing",
  "consultation_duration_minutes": <integer or null if not documented>,
  "diagnoses": ["<diagnosis>", ...],
  "procedures": ["<procedure>", ...],
  "complexity": "low" | "moderate" | "high",
  "location": "<clinic/hospital/telehealth/home>",
  "mbs_categories": ["1", "3"],
  "duration_unknown": <true if duration not documented, false otherwise>
}

Rules:
- Extract only what is explicitly stated or clearly implied in the note
- diagnoses and procedures use plain clinical terms (e.g. "T2DM", "HTN", "ECG")
- complexity: low=routine/simple, moderate=multiple issues or some complexity, high=complex/multi-system
- mbs_categories: include all that apply based on services documented in the note
- duration_unknown must be true when consultation_duration_minutes is null\
"""

USER_TEMPLATE = "Clinical note:\n{note}"


class ParserAgent(BaseAgent):
    """Extracts ClinicalEntities from a raw clinical note."""

    def __init__(self, client: anthropic.AsyncAnthropic) -> None:
        super().__init__(client, MODEL, SYSTEM_PROMPT)

    async def parse(self, note: str) -> ClinicalEntities:
        """Parse a clinical note and return structured entities with MBS categories.

        Raises ValueError if the model returns unparseable or invalid JSON.
        """
        messages = [{"role": "user", "content": USER_TEMPLATE.format(note=note)}]
        message = await self._call(messages, MAX_TOKENS)

        text = message.content[0].text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]

        try:
            data = json.loads(text.strip())
        except json.JSONDecodeError as exc:
            raise ValueError(f"Parser returned invalid JSON: {exc}\nRaw: {text}") from exc

        try:
            return ClinicalEntities(**data)
        except Exception as exc:
            raise ValueError(f"Parser output failed validation: {exc}\nData: {data}") from exc
