"""Pydantic models for all inputs and outputs across the pipeline."""

from typing import Literal

from pydantic import BaseModel, Field


class ClinicalEntities(BaseModel):
    """Structured entities extracted from a raw clinical note by the Parser+Router.

    This is the canonical representation passed to all downstream agents.
    The raw note is never forwarded beyond the Parser — only this struct is.
    """

    provider_type: Literal["GP", "specialist", "hospital"]
    patient_type: Literal["new", "existing"]
    # None means duration was not documented in the note
    consultation_duration_minutes: int | None
    diagnoses: list[str]
    procedures: list[str]
    complexity: Literal["low", "moderate", "high"]
    location: str
    # MBS categories the Router determined are relevant (e.g. ["1", "3"])
    mbs_categories: list[str]
    duration_unknown: bool = False


class MBSItem(BaseModel):
    """A single MBS item as retrieved from the vector store.

    Combines the enriched descriptor (used for retrieval) with claiming rules
    that were extracted from the explanatory notes (used by the validator).
    """

    item_number: int
    descriptor: str
    enriched_descriptor: str
    category: str
    provider_category: str | None
    schedule_fee: float | None
    # Minimum consultation time required to claim this item, or None if not time-based
    time_requirement_minutes: int | None
    # Provider types permitted to claim this item (empty = no restriction)
    provider_restrictions: list[str]
    # Item numbers that cannot be co-claimed with this item
    co_claim_restrictions: list[int]


class CodedItem(BaseModel):
    """A single MBS item selected by the Coder for a clinical note."""

    item: int
    descriptor: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    meets_time_requirement: bool
    flagged_for_review: bool = False


class CodingResult(BaseModel):
    """The complete result of a coding job, written to Postgres and returned by the API."""

    job_id: str
    status: Literal["done", "failed", "flagged"]
    codes: list[CodedItem]
    cache_hit: bool
    coder_used: Literal["haiku", "sonnet", "cache"]
    total_latency_ms: int
    audit_log_id: str
