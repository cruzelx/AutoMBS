"""
POST /notes  — submit a clinical note for coding
GET  /jobs/{job_id} — retrieve the result of a coding job
"""

import json
import logging
import uuid

from arq import ArqRedis
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from src.models.schemas import CodingResult

router = APIRouter()
logger = logging.getLogger(__name__)


class NoteRequest(BaseModel):
    note: str


class JobAccepted(BaseModel):
    job_id: str
    status: str = "queued"


@router.post("/notes", response_model=JobAccepted, status_code=202)
async def submit_note(body: NoteRequest, request: Request) -> JobAccepted:
    """Enqueue a clinical note for coding and return the job ID immediately."""
    if not body.note.strip():
        raise HTTPException(status_code=422, detail="note must not be empty")

    job_id = str(uuid.uuid4())
    arq: ArqRedis = request.app.state.arq

    await arq.enqueue_job("code_note", job_id=job_id, note=body.note)
    logger.info("Enqueued job %s", job_id)

    return JobAccepted(job_id=job_id)


@router.get("/jobs/{job_id}")
async def get_job(job_id: str, request: Request) -> dict:
    """Return the coding result for a job, or pending status if not yet complete."""
    redis = request.app.state.redis
    data = await redis.get(f"job:{job_id}")

    if data is None:
        return {"job_id": job_id, "status": "pending"}

    return json.loads(data)
