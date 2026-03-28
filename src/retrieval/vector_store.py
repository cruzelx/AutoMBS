"""
Async pgvector wrapper for querying MBS items by embedding similarity.

Provides a connection pool and a search method that returns raw row dicts.
Category filtering is applied in SQL to reduce the candidate set before
the similarity sort — this keeps the search scoped to the MBS categories
the Router identified as relevant.
"""

import logging

import asyncpg
from pgvector.asyncpg import register_vector

logger = logging.getLogger(__name__)

SEARCH_QUERY = """
    SELECT
        item_number,
        descriptor,
        enriched_descriptor,
        category,
        provider_category,
        schedule_fee,
        embedding <=> $1 AS distance
    FROM mbs_items
    WHERE category = ANY($2)
    ORDER BY distance
    LIMIT $3
"""


def _pg_dsn(url: str) -> str:
    """Strip the SQLAlchemy driver suffix so asyncpg can parse the URL."""
    return url.replace("postgresql+asyncpg://", "postgresql://")


class AsyncVectorStore:
    """Async connection pool over the mbs_items pgvector table."""

    def __init__(self, database_url: str) -> None:
        self._dsn = _pg_dsn(database_url)
        self._pool: asyncpg.Pool | None = None

    async def connect(self) -> None:
        """Open the connection pool and register the pgvector type."""
        self._pool = await asyncpg.create_pool(self._dsn, init=register_vector)
        logger.info("Vector store connected")

    async def close(self) -> None:
        """Close the connection pool."""
        if self._pool:
            await self._pool.close()

    async def search(
        self,
        embedding: list[float],
        categories: list[str],
        top_k: int = 20,
    ) -> list[dict]:
        """Return the top_k most similar items from the given MBS categories.

        Args:
            embedding:  Query vector generated from the clinical entities.
            categories: MBS category numbers to restrict the search to (e.g. ["1", "3"]).
            top_k:      Maximum number of candidates to return before reranking.

        Returns:
            List of row dicts ordered by ascending cosine distance.
        """
        assert self._pool is not None, "call connect() before search()"
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(SEARCH_QUERY, embedding, categories, top_k)
        return [dict(row) for row in rows]
