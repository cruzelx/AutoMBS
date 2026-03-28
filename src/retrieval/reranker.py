"""
Cross-encoder reranker: narrows the retrieval candidates from 20 to 8.

Uses a local sentence-transformers CrossEncoder model to score each candidate
against the query. The top 8 scores are returned for the Coder agent.

Reranking runs locally (no API call) and is the last filtering step before
the LLM sees any candidates. Keeping the Coder's input to 8 items is a hard
token budget requirement — see CLAUDE.md.
"""

import logging

from sentence_transformers import CrossEncoder

from src.models.schemas import MBSItem

logger = logging.getLogger(__name__)

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_TOP_K = 8


class Reranker:
    """Reranks MBS item candidates using a local cross-encoder model."""

    def __init__(self, model_name: str = RERANKER_MODEL) -> None:
        logger.info("Loading reranker model %s", model_name)
        self._model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[MBSItem],
        top_k: int = DEFAULT_TOP_K,
    ) -> list[MBSItem]:
        """Score each candidate against the query and return the top_k highest-scoring items.

        Args:
            query:      The retrieval query string (diagnoses + procedures).
            candidates: Up to 20 MBSItem candidates from the retriever.
            top_k:      Number of items to return (default 8, as per token budget).

        Returns:
            Reranked list of at most top_k MBSItems, best match first.
        """
        if not candidates:
            return []

        pairs = [(query, item.enriched_descriptor) for item in candidates]
        scores = self._model.predict(pairs)

        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        top = [item for _, item in ranked[:top_k]]

        logger.info(
            "Reranked %d candidates → %d (top score: %.3f)",
            len(candidates),
            len(top),
            ranked[0][0] if ranked else 0,
        )
        return top
