"""
ARQ job definitions.

The single job is code_note: parses a clinical note, retrieves and reranks
MBS candidates, codes with Haiku (escalating to Sonnet if needed), validates
against the rules engine, writes an audit record, and stores the result.

Startup/shutdown manage all shared resources in the ARQ worker context dict.
"""

import dataclasses
import hashlib
import json
import logging
import time

import anthropic
import asyncpg
from redis.asyncio import Redis

from src.agents.coder_haiku import CoderHaikuAgent
from src.agents.coder_sonnet import CoderSonnetAgent
from src.agents.parser import ParserAgent
from src.cache.redis_cache import RedisCache, make_redis
from src.config.settings import settings
from src.models.schemas import CodingResult
from src.retrieval.retriever import Retriever, _build_query
from src.retrieval.reranker import Reranker
from src.retrieval.vector_store import AsyncVectorStore
from src.validation.rules import validate

logger = logging.getLogger(__name__)

ESCALATION_THRESHOLD = 0.9   # escalate to Sonnet if any item confidence below this
JOB_RESULT_TTL = 86400 * 7   # store job results in Redis for 7 days

CREATE_AUDIT_TABLE = """
CREATE TABLE IF NOT EXISTS audit_log (
    id               UUID         PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id           TEXT         NOT NULL,
    note_hash        TEXT         NOT NULL,
    entities         JSONB,
    candidates_n     INT,
    coder_used       TEXT,
    codes            JSONB,
    violations       JSONB,
    status           TEXT,
    input_tokens     INT,
    output_tokens    INT,
    total_latency_ms INT,
    created_at       TIMESTAMPTZ  DEFAULT NOW()
)
"""

INSERT_AUDIT = """
INSERT INTO audit_log
    (job_id, note_hash, entities, candidates_n, coder_used,
     codes, violations, status, input_tokens, output_tokens, total_latency_ms)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
RETURNING id
"""


async def startup(ctx: dict) -> None:
    """Initialise all shared resources and store them in the ARQ worker context."""
    logger.info("Worker starting up")

    redis = make_redis()
    ctx["redis"] = redis
    ctx["cache"] = RedisCache(redis)

    store = AsyncVectorStore(settings.database_url)
    await store.connect()
    ctx["store"] = store
    ctx["retriever"] = Retriever(store)
    ctx["reranker"] = Reranker()

    pg_dsn = settings.database_url.replace("postgresql+asyncpg://", "postgresql://")
    pg_pool = await asyncpg.create_pool(pg_dsn)
    async with pg_pool.acquire() as conn:
        await conn.execute(CREATE_AUDIT_TABLE)
    ctx["pg_pool"] = pg_pool

    anthropic_client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
    ctx["parser"] = ParserAgent(anthropic_client)
    ctx["haiku"] = CoderHaikuAgent(anthropic_client)
    ctx["sonnet"] = CoderSonnetAgent(anthropic_client)

    logger.info("Worker ready")


async def shutdown(ctx: dict) -> None:
    """Close all shared resources cleanly."""
    await ctx["store"].close()
    await ctx["pg_pool"].close()
    await ctx["redis"].aclose()
    logger.info("Worker shut down")


async def code_note(ctx: dict, job_id: str, note: str) -> None:
    """Parse a clinical note, select MBS codes, validate, and store the result.

    All state (result, audit record) is written to Redis and Postgres on completion.
    A crash before the final writes leaves no partial state — the job will be
    retried from the queue.
    """
    start = time.monotonic()

    cache: RedisCache = ctx["cache"]
    parser: ParserAgent = ctx["parser"]
    retriever: Retriever = ctx["retriever"]
    reranker: Reranker = ctx["reranker"]
    haiku: CoderHaikuAgent = ctx["haiku"]
    sonnet: CoderSonnetAgent = ctx["sonnet"]
    pg_pool: asyncpg.Pool = ctx["pg_pool"]
    redis: Redis = ctx["redis"]

    # Hash the raw note for the audit log (no PHI stored beyond this)
    note_hash = hashlib.sha256(note.encode()).hexdigest()

    # --- Parse ---
    entities = await parser.parse(note)
    parser_tokens_in = parser.last_input_tokens
    parser_tokens_out = parser.last_output_tokens

    # --- Exact cache check (post-parse so we normalise before hashing) ---
    cached = await cache.get_exact(entities)
    if cached:
        result = CodingResult(
            job_id=job_id,
            status=cached.status,
            codes=cached.codes,
            cache_hit=True,
            coder_used="cache",
            total_latency_ms=int((time.monotonic() - start) * 1000),
            audit_log_id=cached.audit_log_id,
        )
        await _store_job_result(redis, job_id, result)
        return

    # --- Retrieve and rerank ---
    candidates = await retriever.retrieve(entities)
    query = _build_query(entities)
    top = reranker.rerank(query, candidates)

    # --- Code with Haiku ---
    codes = await haiku.code(entities, top)
    coder_used = "haiku"
    coder_tokens_in = haiku.last_input_tokens
    coder_tokens_out = haiku.last_output_tokens

    # --- Escalate to Sonnet if any item confidence is below threshold ---
    if any(c.confidence < ESCALATION_THRESHOLD for c in codes):
        logger.info("Job %s: escalating to Sonnet (low confidence)", job_id)
        codes = await sonnet.code(entities, top)
        coder_used = "sonnet"
        coder_tokens_in = sonnet.last_input_tokens
        coder_tokens_out = sonnet.last_output_tokens

    # --- Validate ---
    violations = validate(
        [c.item for c in codes],
        entities.consultation_duration_minutes,
    )

    # --- Flag items below confidence threshold ---
    for code in codes:
        if code.confidence < settings.confidence_threshold:
            code.flagged_for_review = True

    # --- Determine job status ---
    if violations:
        status = "flagged"
    elif any(c.flagged_for_review for c in codes):
        status = "flagged"
    else:
        status = "done"

    latency_ms = int((time.monotonic() - start) * 1000)
    total_tokens_in = parser_tokens_in + coder_tokens_in
    total_tokens_out = parser_tokens_out + coder_tokens_out

    # --- Write audit log ---
    audit_id = await _write_audit_log(
        pg_pool, job_id, note_hash, entities, len(top),
        coder_used, codes, violations, status,
        total_tokens_in, total_tokens_out, latency_ms,
    )

    result = CodingResult(
        job_id=job_id,
        status=status,
        codes=codes,
        cache_hit=False,
        coder_used=coder_used,
        total_latency_ms=latency_ms,
        audit_log_id=str(audit_id),
    )

    # --- Cache and store ---
    await cache.set(entities, result)
    await _store_job_result(redis, job_id, result)

    logger.info(
        "Job %s done — status=%s coder=%s codes=%d violations=%d latency=%dms",
        job_id, status, coder_used, len(codes), len(violations), latency_ms,
    )


async def _write_audit_log(
    pool: asyncpg.Pool,
    job_id: str,
    note_hash: str,
    entities,
    candidates_n: int,
    coder_used: str,
    codes: list,
    violations: list,
    status: str,
    input_tokens: int,
    output_tokens: int,
    latency_ms: int,
) -> str:
    """Insert an audit record and return the generated UUID string."""
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            INSERT_AUDIT,
            job_id,
            note_hash,
            json.dumps(entities.model_dump()),
            candidates_n,
            coder_used,
            json.dumps([c.model_dump() for c in codes]),
            json.dumps([dataclasses.asdict(v) for v in violations]),
            status,
            input_tokens,
            output_tokens,
            latency_ms,
        )
    return str(row["id"])


async def _store_job_result(redis: Redis, job_id: str, result: CodingResult) -> None:
    """Store a CodingResult in Redis so the API can retrieve it by job_id."""
    await redis.set(f"job:{job_id}", result.model_dump_json(), ex=JOB_RESULT_TTL)
