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
RETRY_CHUNK_SIZE = 20  # smaller chunks used on retry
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


def _pdf_chunk(reader: PdfReader, page_start: int, page_end: int) -> bytes:
    """Extract pages [page_start, page_end] (1-indexed, inclusive) as PDF bytes."""
    writer = PdfWriter()
    for i in range(page_start - 1, page_end):
        writer.add_page(reader.pages[i])
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _build_requests(reader: PdfReader, ranges: list[tuple[int, int]]) -> list[Request]:
    requests = []
    for page_start, page_end in ranges:
        pdf_b64 = base64.standard_b64encode(_pdf_chunk(reader, page_start, page_end)).decode()
        requests.append(Request(
            custom_id=f"pages-{page_start}-{page_end}",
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
        ))
    return requests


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
    ranges: list[tuple[int, int]],
) -> tuple[list[dict], list[tuple[int, int]]]:
    """Returns (parsed_results, failed_ranges)."""
    range_by_id = {f"pages-{s}-{e}": (s, e) for s, e in ranges}
    parsed, failed = [], []

    for result in client.messages.batches.results(batch_id):
        page_range = range_by_id[result.custom_id]

        if result.result.type != "succeeded":
            logger.warning("Request %s failed (%s)", result.custom_id, result.result.type)
            failed.append(page_range)
            continue

        msg = result.result.message
        if msg.stop_reason == "max_tokens":
            logger.warning("Request %s truncated — will retry with smaller chunks", result.custom_id)
            failed.append(page_range)
            continue

        text = _strip_fences(msg.content[0].text)
        try:
            data = json.loads(text)
            data["_source"] = result.custom_id
            parsed.append(data)
        except json.JSONDecodeError:
            logger.warning("Invalid JSON from %s — will retry", result.custom_id)
            failed.append(page_range)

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
    reader = PdfReader(pdf_path)
    all_results: list[dict] = []

    # Pass 1: full PDF in CHUNK_SIZE-page chunks
    initial_ranges = [
        (s + 1, min(s + CHUNK_SIZE, total_pages))
        for s in range(0, total_pages, CHUNK_SIZE)
    ]
    logger.info("Pass 1: %d chunks of %d pages", len(initial_ranges), CHUNK_SIZE)
    batch_id = _submit_and_poll(client, _build_requests(reader, initial_ranges))
    parsed, failed = _collect(client, batch_id, initial_ranges)
    all_results.extend(parsed)

    # Pass 2: retry failures with smaller chunks
    if failed:
        retry_ranges = [
            (s, min(s + RETRY_CHUNK_SIZE - 1, end))
            for start, end in failed
            for s in range(start, end + 1, RETRY_CHUNK_SIZE)
        ]
        logger.info("Pass 2: retrying %d failed ranges as %d smaller chunks",
                    len(failed), len(retry_ranges))
        batch_id = _submit_and_poll(client, _build_requests(reader, retry_ranges))
        parsed, still_failed = _collect(client, batch_id, retry_ranges)
        all_results.extend(parsed)
        if still_failed:
            logger.warning("%d ranges failed after retry — skipping: %s", len(still_failed), still_failed)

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
