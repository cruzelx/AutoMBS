"""
Enrich MBS item descriptors from legal language to clinical language via Batch API.

Reads data/mbs_items.json, submits to Anthropic Batch API (Haiku),
writes enriched items to data/enriched_items.json.

Usage:
    python -m src.pipeline.enrich
"""

import json
import logging
import time
from pathlib import Path

import re

import anthropic
from anthropic.types.messages.batch_create_params import Request

from src.config.settings import settings

logger = logging.getLogger(__name__)

ITEMS_PATH = Path("data/mbs_items.json")
OUTPUT_PATH = Path("data/enriched_items.json")

ENRICHMENT_PROMPT = """\
Rewrite this MBS (Medicare Benefits Schedule) item descriptor in clinical language \
suitable for embedding and semantic search against real GP and specialist clinical notes.

Item number: {item_number}
Category: {category}
Original descriptor: {descriptor}

Return ONLY valid JSON, no other text:
{{
  "item_number": {item_number},
  "enriched_descriptor": "150-200 word clinical rewrite including: plain-language description, \
4-6 concrete clinical examples using doctor shorthand (T2DM, HTN, SOB, Rx, etc.), \
common synonyms, and what is explicitly excluded"
}}
"""


def _submit_batch(client: anthropic.Anthropic, items: list[dict]) -> str:
    requests = []
    for item in items:
        prompt = ENRICHMENT_PROMPT.format(
            item_number=item["item_number"],
            category=item["category"],
            descriptor=item["descriptor"],
        )
        requests.append(
            Request(
                custom_id=str(item["item_number"]),
                params={
                    "model": "claude-haiku-4-5-20251001",
                    "max_tokens": 512,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
        )

    batch = client.messages.batches.create(requests=requests)
    logger.info("Submitted enrichment batch %s for %d items", batch.id, len(requests))
    return batch.id


def _poll_batch(client: anthropic.Anthropic, batch_id: str) -> None:
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        counts = batch.request_counts
        logger.info(
            "Batch %s — processing: %d, succeeded: %d, errored: %d",
            batch_id,
            counts.processing,
            counts.succeeded,
            counts.errored,
        )
        if batch.processing_status == "ended":
            break
        time.sleep(30)


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0]
    # Fix stray quote after numeric item_number: "item_number": 123" → "item_number": 123
    text = re.sub(r'("item_number":\s*\d+)"', r"\1", text)
    return text.strip()


def _collect_results(
    client: anthropic.Anthropic, batch_id: str, items_by_num: dict[int, dict]
) -> list[dict]:
    enriched = []
    for result in client.messages.batches.results(batch_id):
        item_num = int(result.custom_id)
        original = items_by_num.get(item_num, {})

        if result.result.type != "succeeded":
            logger.warning("Item %d failed: %s", item_num, result.result.type)
            enriched.append({**original, "enriched_descriptor": original.get("descriptor", "")})
            continue

        text = _strip_fences(result.result.message.content[0].text)
        try:
            parsed = json.loads(text)
            enriched.append({**original, "enriched_descriptor": parsed["enriched_descriptor"]})
        except (json.JSONDecodeError, KeyError):
            logger.warning("Could not parse enrichment for item %d", item_num)
            enriched.append({**original, "enriched_descriptor": original.get("descriptor", "")})

    enriched.sort(key=lambda x: x["item_number"])
    return enriched


def enrich(items_path: Path = ITEMS_PATH, output: Path = OUTPUT_PATH) -> Path:
    if not items_path.exists():
        raise FileNotFoundError(f"Items not found at {items_path} — run parse.py first")

    items = json.loads(items_path.read_text())
    logger.info("Enriching %d MBS items", len(items))

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    items_by_num = {item["item_number"]: item for item in items}

    batch_id = _submit_batch(client, items)

    logger.info("Polling for results (this may take several minutes)...")
    _poll_batch(client, batch_id)

    enriched = _collect_results(client, batch_id, items_by_num)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(enriched, indent=2))
    logger.info("Enriched items written to %s", output)
    return output


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    enrich()
