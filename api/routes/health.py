"""GET /health — liveness and dependency check."""

import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health")
async def health(request: Request) -> JSONResponse:
    """Return service status and connectivity to Postgres and Redis."""
    pg_pool = request.app.state.pg_pool
    redis = request.app.state.redis

    pg_ok = True
    try:
        async with pg_pool.acquire() as conn:
            await conn.execute("SELECT 1")
    except Exception:
        pg_ok = False
        logger.warning("Postgres health check failed")

    redis_ok = True
    try:
        await redis.ping()
    except Exception:
        redis_ok = False
        logger.warning("Redis health check failed")

    status = "ok" if pg_ok and redis_ok else "degraded"
    return JSONResponse(
        {"status": status, "postgres": "ok" if pg_ok else "error", "redis": "ok" if redis_ok else "error"},
        status_code=200 if status == "ok" else 503,
    )
