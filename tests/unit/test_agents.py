"""
Unit tests for Parser and Coder agents.

All Anthropic API calls are mocked — no real API calls are made.
Tests verify correct parsing of model output, error handling for bad JSON,
and Pydantic validation of the returned models.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import anthropic
import pytest

from src.agents.coder_haiku import CoderHaikuAgent
from src.agents.coder_sonnet import CoderSonnetAgent
from src.agents.parser import ParserAgent
from src.models.schemas import ClinicalEntities, MBSItem


# --- helpers ---

def _make_client(response_text: str, input_tokens: int = 100, output_tokens: int = 50):
    """Build a mock AsyncAnthropic client that returns the given text."""
    usage = MagicMock()
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens

    message = MagicMock()
    message.content = [MagicMock(text=response_text)]
    message.usage = usage

    client = MagicMock(spec=anthropic.AsyncAnthropic)
    client.messages = MagicMock()
    client.messages.create = AsyncMock(return_value=message)
    return client


VALID_ENTITIES_JSON = json.dumps({
    "provider_type": "GP",
    "patient_type": "existing",
    "consultation_duration_minutes": 25,
    "diagnoses": ["HTN", "T2DM"],
    "procedures": ["BP measurement"],
    "complexity": "moderate",
    "location": "clinic",
    "mbs_categories": ["1"],
    "duration_unknown": False,
})

VALID_CODES_JSON = json.dumps([
    {
        "item": 36,
        "descriptor": "Long GP consultation",
        "confidence": 0.95,
        "reasoning": "25 min consult meets the 20 min threshold",
        "meets_time_requirement": True,
        "flagged_for_review": False,
    }
])

SAMPLE_ITEM = MBSItem(
    item_number=36,
    descriptor="Long GP consultation",
    enriched_descriptor="Extended GP visit for complex patients",
    category="1",
    provider_category="GP",
    schedule_fee=80.10,
    time_requirement_minutes=20,
    provider_restrictions=[],
    co_claim_restrictions=[],
)

SAMPLE_ENTITIES = ClinicalEntities(
    provider_type="GP",
    patient_type="existing",
    consultation_duration_minutes=25,
    diagnoses=["HTN"],
    procedures=[],
    complexity="moderate",
    location="clinic",
    mbs_categories=["1"],
    duration_unknown=False,
)


# --- ParserAgent ---

@pytest.mark.asyncio
async def test_parser_returns_clinical_entities():
    client = _make_client(VALID_ENTITIES_JSON)
    agent = ParserAgent(client)
    result = await agent.parse("54yo male with HTN, 25 min consult")
    assert isinstance(result, ClinicalEntities)
    assert result.provider_type == "GP"
    assert result.consultation_duration_minutes == 25


@pytest.mark.asyncio
async def test_parser_strips_markdown_fences():
    fenced = f"```json\n{VALID_ENTITIES_JSON}\n```"
    client = _make_client(fenced)
    agent = ParserAgent(client)
    result = await agent.parse("some note")
    assert result.patient_type == "existing"


@pytest.mark.asyncio
async def test_parser_records_token_usage():
    client = _make_client(VALID_ENTITIES_JSON, input_tokens=200, output_tokens=80)
    agent = ParserAgent(client)
    await agent.parse("some note")
    assert agent.last_input_tokens == 200
    assert agent.last_output_tokens == 80


@pytest.mark.asyncio
async def test_parser_raises_on_invalid_json():
    client = _make_client("this is not json")
    agent = ParserAgent(client)
    with pytest.raises(ValueError, match="invalid JSON"):
        await agent.parse("some note")


@pytest.mark.asyncio
async def test_parser_raises_on_schema_mismatch():
    client = _make_client(json.dumps({"provider_type": "UNKNOWN_TYPE"}))
    agent = ParserAgent(client)
    with pytest.raises(ValueError, match="failed validation"):
        await agent.parse("some note")


# --- CoderHaikuAgent ---

@pytest.mark.asyncio
async def test_coder_haiku_returns_coded_items():
    client = _make_client(VALID_CODES_JSON)
    agent = CoderHaikuAgent(client)
    results = await agent.code(SAMPLE_ENTITIES, [SAMPLE_ITEM])
    assert len(results) == 1
    assert results[0].item == 36
    assert results[0].confidence == 0.95


@pytest.mark.asyncio
async def test_coder_haiku_strips_markdown_fences():
    fenced = f"```json\n{VALID_CODES_JSON}\n```"
    client = _make_client(fenced)
    agent = CoderHaikuAgent(client)
    results = await agent.code(SAMPLE_ENTITIES, [SAMPLE_ITEM])
    assert results[0].meets_time_requirement is True


@pytest.mark.asyncio
async def test_coder_haiku_returns_empty_list():
    client = _make_client("[]")
    agent = CoderHaikuAgent(client)
    results = await agent.code(SAMPLE_ENTITIES, [SAMPLE_ITEM])
    assert results == []


@pytest.mark.asyncio
async def test_coder_haiku_records_token_usage():
    client = _make_client(VALID_CODES_JSON, input_tokens=300, output_tokens=100)
    agent = CoderHaikuAgent(client)
    await agent.code(SAMPLE_ENTITIES, [SAMPLE_ITEM])
    assert agent.last_input_tokens == 300
    assert agent.last_output_tokens == 100


@pytest.mark.asyncio
async def test_coder_haiku_raises_on_invalid_json():
    client = _make_client("not json at all")
    agent = CoderHaikuAgent(client)
    with pytest.raises(ValueError, match="invalid JSON"):
        await agent.code(SAMPLE_ENTITIES, [SAMPLE_ITEM])


# --- CoderSonnetAgent ---

@pytest.mark.asyncio
async def test_coder_sonnet_uses_higher_token_limit():
    # Verify Sonnet is configured with a higher max_tokens than Haiku
    client = _make_client(VALID_CODES_JSON)
    haiku = CoderHaikuAgent(client)
    sonnet = CoderSonnetAgent(client)
    assert sonnet._max_tokens > haiku._max_tokens


@pytest.mark.asyncio
async def test_coder_sonnet_returns_coded_items():
    client = _make_client(VALID_CODES_JSON)
    agent = CoderSonnetAgent(client)
    results = await agent.code(SAMPLE_ENTITIES, [SAMPLE_ITEM])
    assert results[0].item == 36


# --- BaseAgent retry ---

@pytest.mark.asyncio
async def test_agent_retries_on_rate_limit():
    usage = MagicMock()
    usage.input_tokens = 10
    usage.output_tokens = 10
    message = MagicMock()
    message.content = [MagicMock(text=VALID_ENTITIES_JSON)]
    message.usage = usage

    client = MagicMock(spec=anthropic.AsyncAnthropic)
    client.messages = MagicMock()
    # Fail twice with RateLimitError, succeed on third attempt
    client.messages.create = AsyncMock(side_effect=[
        anthropic.RateLimitError("rate limited", response=MagicMock(), body={}),
        anthropic.RateLimitError("rate limited", response=MagicMock(), body={}),
        message,
    ])

    agent = ParserAgent(client)
    with patch("src.agents.base.asyncio.sleep", new_callable=AsyncMock):
        result = await agent.parse("some note")

    assert result.provider_type == "GP"
    assert client.messages.create.call_count == 3


@pytest.mark.asyncio
async def test_agent_raises_after_max_retries():
    client = MagicMock(spec=anthropic.AsyncAnthropic)
    client.messages = MagicMock()
    client.messages.create = AsyncMock(
        side_effect=anthropic.RateLimitError("rate limited", response=MagicMock(), body={})
    )

    agent = ParserAgent(client)
    with patch("src.agents.base.asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(anthropic.RateLimitError):
            await agent.parse("some note")

    assert client.messages.create.call_count == 3
