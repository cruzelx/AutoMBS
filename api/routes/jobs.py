"""GET /jobs — list recent coding jobs from the audit log."""

import logging

from fastapi import APIRouter, Request

router = APIRouter()
logger = logging.getLogger(__name__)

LIST_JOBS = """
SELECT job_id, coder_used, status, total_latency_ms, created_at
FROM audit_log
ORDER BY created_at DESC
LIMIT $1
"""


@router.get("/jobs")
async def list_jobs(request: Request, limit: int = 20) -> list[dict]:
    """Return the most recent coding jobs from the audit log."""
    pg_pool = request.app.state.pg_pool
    async with pg_pool.acquire() as conn:
        rows = await conn.fetch(LIST_JOBS, min(limit, 100))
    return [
        {
            "job_id": row["job_id"],
            "coder_used": row["coder_used"],
            "status": row["status"],
            "total_latency_ms": row["total_latency_ms"],
            "created_at": row["created_at"].isoformat(),
        }
        for row in rows
    ]
