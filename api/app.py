"""
FastAPI application entry point.

Manages shared resources (Postgres pool, Redis, ARQ pool) via lifespan,
attaches them to app.state so routes can access them through request.app.state.

Run with:
    python -m api.app
"""

import logging
from contextlib import asynccontextmanager

import asyncpg
from arq import create_pool
from arq.connections import RedisSettings
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from api.routes import health, jobs, notes
from src.cache.redis_cache import make_redis
from src.config.settings import settings
from src.queue.tasks import CREATE_AUDIT_TABLE

logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Open shared connections on startup, close them on shutdown."""
    pg_dsn = settings.database_url.replace("postgresql+asyncpg://", "postgresql://")
    app.state.pg_pool = await asyncpg.create_pool(pg_dsn)
    async with app.state.pg_pool.acquire() as conn:
        await conn.execute(CREATE_AUDIT_TABLE)

    app.state.redis = make_redis()
    app.state.arq = await create_pool(RedisSettings.from_dsn(settings.redis_url))

    logger.info("API started")
    yield

    await app.state.pg_pool.close()
    await app.state.redis.aclose()
    await app.state.arq.aclose()
    logger.info("API shut down")


app = FastAPI(title="Auto-MBS", lifespan=lifespan)

app.include_router(health.router)
app.include_router(notes.router)
app.include_router(jobs.router)
app.mount("/", StaticFiles(directory="api/static", html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=True)
