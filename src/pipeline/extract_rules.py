"""
Extract MBS claiming rules from the explanatory notes PDF via Batch API.

Reads the PDF in chunks, submits to Anthropic Batch API (Haiku),
and writes structured rules to data/rules_raw.json.

Usage:
    python -m src.pipeline.extract_rules
"""

import base64
import io
import json
import logging
import time
from pathlib import Path

import anthropic
from anthropic.types.messages.batch_create_params import Request
from pypdf import PdfReader, PdfWriter

from src.config.settings import settings

logger = logging.getLogger(__name__)

PDF_PATH = Path("data/mbs_explanatory_notes.pdf")
OUTPUT_PATH = Path("data/rules_raw.json")
CHUNK_SIZE = 40        # initial pages per chunk
MIN_CHUNK_SIZE = 10    # smallest chunk allowed on retry
MAX_TOKENS = 8192

EXTRACTION_PROMPT = """\
You are extracting structured MBS (Medicare Benefits Schedule) claiming rules from this section of the MBS Explanatory Notes.

Extract ALL of the following that appear in this section. Return ONLY valid JSON, no other text.

{
  "co_claiming_restrictions": [
    {
      "items": [23, 36],
      "restriction": "cannot be claimed on the same day",
      "condition": null,
      "notes": "brief explanation or null"
    }
  ],
  "time_thresholds": [
    {
      "item": 36,
      "min_minutes": 20,
      "notes": "brief explanation or null"
    }
  ],
  "provider_restrictions": [
    {
      "item": 23,
      "provider_types": ["GP"],
      "notes": "brief explanation or null"
    }
  ],
  "patient_restrictions": [
    {
      "item": 5000,
      "patient_type": "new",
      "notes": "brief explanation or null"
    }
  ],
  "duplicate_restrictions": [
    {
      "item": 23,
      "notes": "cannot be claimed more than once per day per patient"
    }
  ]
}

Rules:
- Include only rules explicitly stated in the text. Do not infer.
- If a section has no rules of a type, return an empty list for that key.
- Item numbers must be integers.
- "condition" in co_claiming_restrictions is for conditional restrictions (e.g. "only if X"), otherwise null.
"""


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0]
    return text.strip()


def _pdf_chunk(pdf_path: Path, page_start: int, page_end: int) -> bytes:
    """Extract pages [page_start, page_end] (1-indexed, inclusive) as PDF bytes."""
    reader = PdfReader(pdf_path)
    writer = PdfWriter()
    for i in range(page_start - 1, page_end):
        writer.add_page(reader.pages[i])
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_request(custom_id: str, pdf_bytes: bytes) -> Request:
    pdf_b64 = base64.standard_b64encode(pdf_bytes).decode()
    return Request(
        custom_id=custom_id,
        params={
            "model": "claude-haiku-4-5-20251001",
            "max_tokens": MAX_TOKENS,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "document", "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": pdf_b64,
                    }},
                    {"type": "text", "text": EXTRACTION_PROMPT},
                ],
            }],
        },
    )


def _submit_and_poll(client: anthropic.Anthropic, requests: list[Request]) -> str:
    batch = client.messages.batches.create(requests=requests)
    logger.info("Submitted batch %s (%d requests)", batch.id, len(requests))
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
    page_ranges: dict[str, tuple[int, int]],
) -> tuple[list[dict], list[tuple[int, int]]]:
    """
    Returns (parsed_results, failed_ranges).
    failed_ranges are page ranges that either errored or returned truncated/invalid JSON.
    """
    parsed, failed = [], []
    for result in client.messages.batches.results(batch_id):
        page_start, page_end = page_ranges[result.custom_id]
        if result.result.type != "succeeded":
            logger.warning("Request %s failed (%s)", result.custom_id, result.result.type)
            failed.append((page_start, page_end))
            continue

        msg = result.result.message
        if msg.stop_reason == "max_tokens":
            logger.warning("Request %s hit max_tokens — will retry with smaller chunks", result.custom_id)
            failed.append((page_start, page_end))
            continue

        text = _strip_fences(msg.content[0].text)
        try:
            data = json.loads(text)
            data["_source"] = result.custom_id
            parsed.append(data)
        except json.JSONDecodeError:
            logger.warning("Invalid JSON from %s — will retry with smaller chunks", result.custom_id)
            failed.append((page_start, page_end))

    return parsed, failed


def _merge(results: list[dict]) -> dict:
    merged: dict[str, list] = {
        "co_claiming_restrictions": [],
        "time_thresholds": [],
        "provider_restrictions": [],
        "patient_restrictions": [],
        "duplicate_restrictions": [],
    }
    for r in results:
        for key in merged:
            merged[key].extend(r.get(key, []))

    # Deduplicate co-claiming restrictions by normalised item set
    seen: set[tuple] = set()
    deduped = []
    for rule in merged["co_claiming_restrictions"]:
        items = [i for i in rule.get("items", []) if i is not None]
        if not items:
            continue
        rule["items"] = items
        key = tuple(sorted(items))
        if key not in seen:
            seen.add(key)
            deduped.append(rule)
    merged["co_claiming_restrictions"] = deduped

    return merged


def extract(pdf_path: Path = PDF_PATH, output: Path = OUTPUT_PATH) -> Path:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)
    logger.info("PDF has %d pages", total_pages)

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    all_results: list[dict] = []

    # Build initial page ranges
    pending: list[tuple[int, int]] = [
        (s + 1, min(s + CHUNK_SIZE, total_pages))
        for s in range(0, total_pages, CHUNK_SIZE)
    ]
    chunk_size = CHUNK_SIZE

    while pending:
        logger.info("Submitting %d chunks (chunk size: %d pages)", len(pending), chunk_size)

        page_ranges = {f"pages-{s}-{e}": (s, e) for s, e in pending}
        requests = [
            _make_request(cid, _pdf_chunk(pdf_path, s, e))
            for cid, (s, e) in page_ranges.items()
        ]

        batch_id = _submit_and_poll(client, requests)
        parsed, failed = _collect(client, batch_id, page_ranges)
        all_results.extend(parsed)

        if not failed:
            break

        # Halve chunk size and re-split failed ranges
        chunk_size = max(chunk_size // 2, MIN_CHUNK_SIZE)
        pending = []
        for start, end in failed:
            for s in range(start, end + 1, chunk_size):
                pending.append((s, min(s + chunk_size - 1, end)))

        if chunk_size == MIN_CHUNK_SIZE and failed:
            logger.warning(
                "%d ranges still failing at minimum chunk size — skipping: %s",
                len(failed), failed,
            )
            break

    merged = _merge(all_results)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(merged, indent=2))

    logger.info(
        "Done — co-claiming: %d, time: %d, provider: %d, patient: %d, duplicate: %d",
        len(merged["co_claiming_restrictions"]),
        len(merged["time_thresholds"]),
        len(merged["provider_restrictions"]),
        len(merged["patient_restrictions"]),
        len(merged["duplicate_restrictions"]),
    )
    return output


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    extract()
