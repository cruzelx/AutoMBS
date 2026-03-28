"""
Enrich MBS item descriptors from legal language to clinical language via Batch API.

Reads data/mbs_items.json, submits to Anthropic Batch API (Haiku),
writes enriched items to data/enriched_items.json.

Usage:
    python -m src.pipeline.enrich
"""

import json
import logging
import re
import time
from pathlib import Path

import anthropic
from anthropic.types.messages.batch_create_params import Request

from src.config.settings import settings

logger = logging.getLogger(__name__)

ITEMS_PATH = Path("data/mbs_items.json")
OUTPUT_PATH = Path("data/enriched_items.json")
MAX_RETRIES = 2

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


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0]
    # Fix stray quote after numeric item_number: "item_number": 123" → "item_number": 123
    text = re.sub(r'("item_number":\s*\d+)"', r"\1", text)
    return text.strip()


def _make_requests(items: list[dict]) -> list[Request]:
    return [
        Request(
            custom_id=str(item["item_number"]),
            params={
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 512,
                "messages": [{"role": "user", "content": ENRICHMENT_PROMPT.format(
                    item_number=item["item_number"],
                    category=item["category"],
                    descriptor=item["descriptor"],
                )}],
            },
        )
        for item in items
    ]


def _submit_and_poll(client: anthropic.Anthropic, requests: list[Request]) -> str:
    batch = client.messages.batches.create(requests=requests)
    logger.info("Submitted batch %s (%d items)", batch.id, len(requests))
    while True:
        batch = client.messages.batches.retrieve(batch.id)
        counts = batch.request_counts
        logger.info("Batch %s — processing: %d, succeeded: %d, errored: %d",
                    batch.id, counts.processing, counts.succeeded, counts.errored)
        if batch.processing_status == "ended":
            return batch.id
        time.sleep(30)


def _collect(
    client: anthropic.Anthropic,
    batch_id: str,
    items_by_num: dict[int, dict],
) -> tuple[dict[int, str], list[int]]:
    """
    Returns (enriched: {item_number: enriched_descriptor}, failed_item_numbers).
    """
    enriched: dict[int, str] = {}
    failed: list[int] = []

    for result in client.messages.batches.results(batch_id):
        item_num = int(result.custom_id)

        if result.result.type != "succeeded":
            logger.warning("Item %d API error: %s", item_num, result.result.type)
            failed.append(item_num)
            continue

        text = _strip_fences(result.result.message.content[0].text)
        try:
            parsed = json.loads(text)
            enriched[item_num] = parsed["enriched_descriptor"]
        except (json.JSONDecodeError, KeyError):
            logger.warning("Item %d: invalid JSON — will retry", item_num)
            failed.append(item_num)

    return enriched, failed


def enrich(items_path: Path = ITEMS_PATH, output: Path = OUTPUT_PATH) -> Path:
    if not items_path.exists():
        raise FileNotFoundError(f"Items not found at {items_path} — run parse.py first")

    items = json.loads(items_path.read_text())
    logger.info("Enriching %d MBS items", len(items))

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    items_by_num = {item["item_number"]: item for item in items}

    all_enriched: dict[int, str] = {}
    pending = list(items)

    for attempt in range(1, MAX_RETRIES + 2):  # initial + MAX_RETRIES retries
        if not pending:
            break

        if attempt > 1:
            logger.info("Retry %d/%d for %d items", attempt - 1, MAX_RETRIES, len(pending))

        requests = _make_requests(pending)
        batch_id = _submit_and_poll(client, requests)
        enriched, failed_nums = _collect(client, batch_id, items_by_num)
        all_enriched.update(enriched)

        if not failed_nums:
            break

        if attempt == MAX_RETRIES + 1:
            logger.warning(
                "%d items failed after all retries — using raw descriptor: %s",
                len(failed_nums), failed_nums,
            )
            break

        pending = [items_by_num[n] for n in failed_nums]

    # Build output: enriched where available, raw descriptor as fallback
    result_items = []
    fallback_count = 0
    for item in sorted(items, key=lambda x: x["item_number"]):
        num = item["item_number"]
        if num in all_enriched:
            result_items.append({**item, "enriched_descriptor": all_enriched[num]})
        else:
            result_items.append({**item, "enriched_descriptor": item["descriptor"]})
            fallback_count += 1

    if fallback_count:
        logger.warning("%d items using raw descriptor fallback", fallback_count)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result_items, indent=2))
    logger.info("Enriched items written to %s (%d items)", output, len(result_items))
    return output


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    enrich()
