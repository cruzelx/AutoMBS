"""
Hybrid retriever: semantic search over pgvector filtered by MBS category.

Takes ClinicalEntities from the Parser, generates a query embedding from the
extracted diagnoses and procedures, and returns the top-K MBSItem candidates
enriched with rules data (time thresholds and co-claiming restrictions).

The query is built from structured entities only — the raw clinical note is
never passed here. This keeps token usage down and ensures the query reflects
what the Parser extracted rather than raw doctor shorthand.
"""

import logging

from sentence_transformers import SentenceTransformer

from src.models.schemas import ClinicalEntities, MBSItem
from src.retrieval.vector_store import AsyncVectorStore
from src.validation.rules import _co_claim_index, _time_index

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_TOP_K = 20


def _build_query(entities: ClinicalEntities) -> str:
    """Construct a retrieval query string from parsed clinical entities.

    Joins diagnoses and procedures into a single string. These are the most
    semantically relevant fields for matching against enriched MBS descriptors.
    """
    parts = entities.diagnoses + entities.procedures
    return ", ".join(parts) if parts else ""


def _row_to_mbs_item(row: dict) -> MBSItem:
    """Convert a raw DB row dict into an MBSItem, attaching rules from the index.

    time_requirement_minutes is set to the minimum duration threshold for the item,
    or None if no time rule exists. co_claim_restrictions is the list of item
    numbers that cannot be co-claimed with this item.
    """
    item_number = row["item_number"]

    time_threshold = _time_index.get(item_number)
    # Use the minimum bound as the single time requirement on the schema field
    time_requirement = time_threshold[0] if time_threshold else None

    co_claim = sorted(_co_claim_index.get(item_number, set()))

    return MBSItem(
        item_number=item_number,
        descriptor=row["descriptor"],
        enriched_descriptor=row["enriched_descriptor"],
        category=row["category"],
        provider_category=row.get("provider_category"),
        schedule_fee=row.get("schedule_fee"),
        time_requirement_minutes=time_requirement,
        provider_restrictions=[],
        co_claim_restrictions=co_claim,
    )


class Retriever:
    """Retrieves MBS item candidates for a set of clinical entities."""

    def __init__(
        self,
        store: AsyncVectorStore,
        model_name: str = EMBEDDING_MODEL,
    ) -> None:
        logger.info("Loading embedding model %s", model_name)
        self._store = store
        self._model = SentenceTransformer(model_name)

    async def retrieve(
        self,
        entities: ClinicalEntities,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[MBSItem]:
        """Return up to top_k MBS item candidates ranked by embedding similarity.

        Args:
            entities: Structured entities from the Parser+Router.
            top_k:    Number of candidates to return (default 20, consumed by reranker).

        Returns:
            List of MBSItem ordered by cosine similarity to the query.
        """
        query = _build_query(entities)
        if not query:
            logger.warning("Empty retrieval query — no diagnoses or procedures extracted")
            return []

        embedding = self._model.encode(query).tolist()
        rows = await self._store.search(embedding, entities.mbs_categories, top_k)
        candidates = [_row_to_mbs_item(row) for row in rows]

        logger.info(
            "Retrieved %d candidates for query %r (categories: %s)",
            len(candidates),
            query[:60],
            entities.mbs_categories,
        )
        return candidates
