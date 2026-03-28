"""
Load enriched MBS items into pgvector.

Reads data/enriched_items.json, generates embeddings from enriched_descriptor
using a local sentence-transformers model, and upserts all rows into the
mbs_items table. Safe to re-run — existing rows are updated in place.

Usage:
    python -m src.pipeline.embed
"""

import json
import logging
from pathlib import Path

import numpy as np

import psycopg2
from pgvector.psycopg2 import register_vector
from psycopg2.extras import execute_values
from sentence_transformers import SentenceTransformer

from src.config.settings import settings

logger = logging.getLogger(__name__)

ENRICHED_PATH = Path("data/enriched_items.json")
EMBEDDINGS_CACHE = Path("data/embeddings_cache.npy")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
BATCH_SIZE = 256

CREATE_EXTENSION = "CREATE EXTENSION IF NOT EXISTS vector"

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS mbs_items (
    item_number         INTEGER PRIMARY KEY,
    descriptor          TEXT    NOT NULL,
    enriched_descriptor TEXT    NOT NULL,
    category            TEXT    NOT NULL,
    provider_category   TEXT,
    schedule_fee        REAL,
    embedding           vector(384)
)
"""

UPSERT = """
INSERT INTO mbs_items
    (item_number, descriptor, enriched_descriptor, category, provider_category,
     schedule_fee, embedding)
VALUES %s
ON CONFLICT (item_number) DO UPDATE SET
    descriptor          = EXCLUDED.descriptor,
    enriched_descriptor = EXCLUDED.enriched_descriptor,
    category            = EXCLUDED.category,
    provider_category   = EXCLUDED.provider_category,
    schedule_fee        = EXCLUDED.schedule_fee,
    embedding           = EXCLUDED.embedding
"""


def _pg_dsn(url: str) -> str:
    """Convert a SQLAlchemy-style asyncpg URL to a psycopg2-compatible DSN.

    Strips the '+asyncpg' driver suffix so psycopg2 can parse the URL.
    """
    return url.replace("postgresql+asyncpg://", "postgresql://")


def embed(enriched_path: Path = ENRICHED_PATH) -> None:
    """Generate embeddings for all enriched MBS items and upsert into Postgres."""
    if not enriched_path.exists():
        raise FileNotFoundError(f"Enriched items not found at {enriched_path} — run enrich.py first")

    items = json.loads(enriched_path.read_text())
    logger.info("Loaded %d enriched items", len(items))

    texts = [item["enriched_descriptor"] for item in items]

    if EMBEDDINGS_CACHE.exists():
        logger.info("Loading embeddings from cache %s", EMBEDDINGS_CACHE)
        embeddings = np.load(EMBEDDINGS_CACHE)
    else:
        logger.info("Loading embedding model %s", EMBEDDING_MODEL)
        model = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Generating embeddings (batch size %d)", BATCH_SIZE)
        embeddings = model.encode(texts, batch_size=BATCH_SIZE, show_progress_bar=True)
        np.save(EMBEDDINGS_CACHE, embeddings)
        logger.info("Embeddings cached to %s", EMBEDDINGS_CACHE)

    conn = psycopg2.connect(_pg_dsn(settings.database_url))

    try:
        with conn.cursor() as cur:
            # Extension must exist before register_vector can find the vector type
            cur.execute(CREATE_EXTENSION)
        conn.commit()
        register_vector(conn)

        with conn.cursor() as cur:
            cur.execute(CREATE_TABLE)

            rows = [
                (
                    item["item_number"],
                    item["descriptor"],
                    item["enriched_descriptor"],
                    item["category"],
                    item.get("provider_category"),
                    item.get("schedule_fee"),
                    embedding.tolist(),
                )
                for item, embedding in zip(items, embeddings)
            ]
            execute_values(cur, UPSERT, rows)

        conn.commit()
        logger.info("Upserted %d items into mbs_items", len(rows))
    finally:
        conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    embed()
