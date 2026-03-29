"""
Entity normalisation for stable cache keys.

Converts ClinicalEntities into a canonical dict so that two clinically
identical consultations produce the same cache key regardless of how the
Parser phrased the extracted terms.

Normalisation rules:
- diagnoses and procedures: lowercased and sorted alphabetically
- location: lowercased and stripped
- mbs_categories: sorted
- All other fields (provider_type, patient_type, complexity, duration) are
  kept as-is — they are already enums or scalars with no formatting variance
"""

import hashlib
import json

from src.models.schemas import ClinicalEntities


def normalise(entities: ClinicalEntities) -> dict:
    """Return a canonical dict from ClinicalEntities suitable for hashing."""
    return {
        "provider_type": entities.provider_type,
        "patient_type": entities.patient_type,
        "consultation_duration_minutes": entities.consultation_duration_minutes,
        "diagnoses": sorted(d.lower().strip() for d in entities.diagnoses),
        "procedures": sorted(p.lower().strip() for p in entities.procedures),
        "complexity": entities.complexity,
        "location": entities.location.lower().strip(),
        "mbs_categories": sorted(entities.mbs_categories),
        "duration_unknown": entities.duration_unknown,
    }


def cache_key(entities: ClinicalEntities) -> str:
    """Return a stable SHA-256 hex cache key for the given ClinicalEntities."""
    canonical = normalise(entities)
    # sort_keys ensures dict ordering doesn't affect the hash
    payload = json.dumps(canonical, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()
