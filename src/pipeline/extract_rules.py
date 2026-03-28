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
CHUNK_SIZE = 40  # pages per batch request — balances size vs granularity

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


def _chunk_pdf(pdf_path: Path, chunk_size: int) -> list[tuple[int, int, bytes]]:
    reader = PdfReader(pdf_path)
    total = len(reader.pages)
    logger.info("PDF has %d pages, splitting into chunks of %d", total, chunk_size)

    chunks = []
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        writer = PdfWriter()
        for i in range(start, end):
            writer.add_page(reader.pages[i])
        buf = io.BytesIO()
        writer.write(buf)
        chunks.append(
            (start + 1, end, buf.getvalue())
        )  # 1-indexed page nums for logging

    logger.info("Created %d chunks", len(chunks))
    return chunks


def _submit_batch(
    client: anthropic.Anthropic, chunks: list[tuple[int, int, bytes]]
) -> str:
    requests = []
    for page_start, page_end, pdf_bytes in chunks:
        pdf_b64 = base64.standard_b64encode(pdf_bytes).decode()
        requests.append(
            Request(
                custom_id=f"pages-{page_start}-{page_end}",
                params={
                    "model": "claude-haiku-4-5-20251001",
                    "max_tokens": 8192,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "document",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "application/pdf",
                                        "data": pdf_b64,
                                    },
                                },
                                {"type": "text", "text": EXTRACTION_PROMPT},
                            ],
                        }
                    ],
                },
            )
        )

    batch = client.messages.batches.create(requests=requests)
    logger.info("Submitted batch %s with %d requests", batch.id, len(requests))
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


def _collect_results(client: anthropic.Anthropic, batch_id: str) -> list[dict]:
    results = []
    for result in client.messages.batches.results(batch_id):
        if result.result.type != "succeeded":
            logger.warning(
                "Request %s failed: %s", result.custom_id, result.result.type
            )
            continue
        text = _strip_fences(result.result.message.content[0].text)
        try:
            parsed = json.loads(text)
            parsed["_source"] = result.custom_id
            results.append(parsed)
        except json.JSONDecodeError:
            logger.warning("Could not parse JSON from %s", result.custom_id)

    return results


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0]
    return text.strip()


def _merge_results(results: list[dict]) -> dict:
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

    # Deduplicate co-claiming restrictions by item pair
    seen = set()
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

    logger.info(
        "Merged: %d co-claiming, %d time, %d provider, %d patient, %d duplicate restrictions",
        len(merged["co_claiming_restrictions"]),
        len(merged["time_thresholds"]),
        len(merged["provider_restrictions"]),
        len(merged["patient_restrictions"]),
        len(merged["duplicate_restrictions"]),
    )
    return merged


def retry_failed(
    batch_id: str,
    pdf_path: Path = PDF_PATH,
    output: Path = OUTPUT_PATH,
) -> Path:
    """Re-submit only the chunks that failed JSON parsing in a previous batch."""
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    # Find failed chunk IDs from the previous batch
    failed_ids: set[str] = set()
    for result in client.messages.batches.results(batch_id):
        if result.result.type != "succeeded":
            failed_ids.add(result.custom_id)
            continue
        text = _strip_fences(result.result.message.content[0].text)
        try:
            json.loads(text)
        except json.JSONDecodeError:
            failed_ids.add(result.custom_id)

    if not failed_ids:
        logger.info("No failed chunks to retry")
        return output

    logger.info("Retrying %d failed chunks: %s", len(failed_ids), sorted(failed_ids))

    # Rebuild only the failed chunks from the PDF
    all_chunks = _chunk_pdf(pdf_path, CHUNK_SIZE)
    failed_chunks = [c for c in all_chunks if f"pages-{c[0]}-{c[1]}" in failed_ids]

    new_batch_id = _submit_batch(client, failed_chunks)
    _poll_batch(client, new_batch_id)
    new_results = _collect_results(client, new_batch_id)

    # Combine existing + new results and re-deduplicate the whole set
    existing = json.loads(output.read_text()) if output.exists() else {}
    combined = new_results + [
        {
            "_source": "existing",
            **{
                k: existing.get(k, [])
                for k in (
                    "co_claiming_restrictions",
                    "time_thresholds",
                    "provider_restrictions",
                    "patient_restrictions",
                    "duplicate_restrictions",
                )
            },
        }
    ]
    merged = _merge_results(combined)

    output.write_text(json.dumps(merged, indent=2))
    logger.info("Retry complete — updated %s", output)
    return output


def extract(pdf_path: Path = PDF_PATH, output: Path = OUTPUT_PATH) -> Path:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    chunks = _chunk_pdf(pdf_path, CHUNK_SIZE)
    batch_id = _submit_batch(client, chunks)

    logger.info("Polling for results (this may take several minutes)...")
    _poll_batch(client, batch_id)

    results = _collect_results(client, batch_id)
    merged = _merge_results(results)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(merged, indent=2))
    logger.info("Rules written to %s", output)
    return output


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    extract()
