"""
ARQ worker entrypoint.

Run with:
    python -m src.queue.worker

max_jobs=1 is intentional — agents store last_input_tokens / last_output_tokens
on the instance for audit logging, which is only safe when one job runs at a time
per worker process. Scale horizontally (multiple worker processes) rather than
increasing max_jobs.
"""

from arq.connections import RedisSettings

from src.config.settings import settings
from src.queue.tasks import code_note, shutdown, startup


class WorkerSettings:
    functions = [code_note]
    on_startup = startup
    on_shutdown = shutdown
    max_jobs = 1
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
