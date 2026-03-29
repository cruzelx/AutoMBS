"""
Two-level Redis cache for coding results.

Level 1 — exact: keyed on SHA-256 of normalised ClinicalEntities.
    A hit means we have seen this exact clinical scenario before.

Level 2 — similarity: keyed on a coarser fingerprint (provider + diagnoses only).
    Returns a list of exact-level hashes for similar past encounters.
    The caller can inspect those results and decide if one is close enough to reuse.

Key schema:
    coding:exact:{sha256}         → JSON CodingResult, TTL = cache_ttl_days
    coding:similar:{fingerprint}  → Redis set of sha256 hashes, same TTL

The similarity level exists so a consult for "HTN, T2DM" at 30 min can reuse
a cached result from a prior "HTN, T2DM" consult at 25 min, if the worker judges
the difference immaterial. The cache never makes that decision — it only surfaces
candidates.
"""

import json
import logging

from redis.asyncio import Redis

from src.cache.normalise import cache_key, normalise
from src.config.settings import settings
from src.models.schemas import ClinicalEntities, CodingResult

logger = logging.getLogger(__name__)

EXACT_PREFIX = "coding:exact:"
SIMILAR_PREFIX = "coding:similar:"


def _similar_fingerprint(entities: ClinicalEntities) -> str:
    """Coarse fingerprint for similarity lookup: provider type + sorted diagnoses.

    Intentionally excludes duration, complexity, and procedures so minor
    clinical variations still surface as similar candidates.
    """
    diagnoses = ",".join(sorted(d.lower().strip() for d in entities.diagnoses))
    return f"{entities.provider_type}:{diagnoses}"


class RedisCache:
    """Async two-level cache backed by Redis."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis
        self._ttl = settings.cache_ttl_days * 86400  # convert days to seconds

    async def get_exact(self, entities: ClinicalEntities) -> CodingResult | None:
        """Return a cached CodingResult for an exact entity match, or None."""
        key = EXACT_PREFIX + cache_key(entities)
        data = await self._redis.get(key)
        if data is None:
            return None
        logger.info("Cache hit (exact): %s", key)
        return CodingResult(**json.loads(data))

    async def get_similar(self, entities: ClinicalEntities) -> list[CodingResult]:
        """Return cached results for similar past encounters.

        Looks up the coarse fingerprint index and fetches each matching exact entry.
        Returns an empty list if no similar results exist.
        """
        fingerprint = _similar_fingerprint(entities)
        hashes = await self._redis.smembers(SIMILAR_PREFIX + fingerprint)
        if not hashes:
            return []

        results = []
        for h in hashes:
            data = await self._redis.get(EXACT_PREFIX + h.decode())
            if data:
                results.append(CodingResult(**json.loads(data)))

        logger.info("Cache similar: %d candidates for fingerprint %r", len(results), fingerprint)
        return results

    async def set(self, entities: ClinicalEntities, result: CodingResult) -> None:
        """Store a CodingResult under both the exact key and the similarity index."""
        exact_hash = cache_key(entities)
        exact_key = EXACT_PREFIX + exact_hash
        fingerprint_key = SIMILAR_PREFIX + _similar_fingerprint(entities)

        await self._redis.set(exact_key, result.model_dump_json(), ex=self._ttl)
        # Add this hash to the similarity set so future similar queries find it
        await self._redis.sadd(fingerprint_key, exact_hash)
        await self._redis.expire(fingerprint_key, self._ttl)

        logger.info("Cached result under exact key %s", exact_key)


def make_redis() -> Redis:
    """Create an async Redis client from settings."""
    return Redis.from_url(settings.redis_url, decode_responses=False)
