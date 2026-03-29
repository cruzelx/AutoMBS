# Auto-MBS Architecture

## System Overview

Takes free-form clinical notes and returns validated MBS item numbers for Medicare billing. No human review step. Every wrong code is a compliance risk — the design reflects that.

---

## Components

### Status legend
- `[x]` Built
- `[ ]` Not yet built

---

### Data Pipeline (build-time)

| Status | Module | Description |
|--------|--------|-------------|
| `[x]` | `src/pipeline/download.py` | Downloads MBS XML from mbsonline.gov.au |
| `[x]` | `src/pipeline/parse.py` | Parses XML into structured item dicts → `data/mbs_items.json` |
| `[x]` | `src/pipeline/extract_rules.py` | Extracts claiming rules from explanatory notes PDF via Batch API → `data/rules_raw.json` |
| `[x]` | `src/pipeline/enrich.py` | Rewrites legal descriptors into clinical language via Batch API → `data/enriched_items.json` |
| `[x]` | `src/pipeline/embed.py` | Generates embeddings and upserts all items into pgvector |

---

### Validation

| Status | Module | Description |
|--------|--------|-------------|
| `[x]` | `src/validation/rules.py` | Deterministic rules engine — co-claiming, time thresholds (min+max), duplicates |

Rules are loaded from `data/rules_raw.json` at import time into in-memory indexes.
Provider and patient restrictions not yet enforced (raw data strings don't map cleanly to runtime types).

---

### Retrieval

| Status | Module | Description |
|--------|--------|-------------|
| `[x]` | `src/retrieval/vector_store.py` | Async pgvector wrapper — category-filtered cosine similarity search |
| `[x]` | `src/retrieval/retriever.py` | Builds query from clinical entities, retrieves top-20 candidates |
| `[x]` | `src/retrieval/reranker.py` | Cross-encoder reranker (ms-marco-MiniLM-L-6-v2), top-20 → top-8 |

---

### Agents

| Status | Module | Description |
|--------|--------|-------------|
| `[x]` | `src/agents/base.py` | BaseAgent with retry/backoff loop and system prompt caching |
| `[x]` | `src/agents/parser.py` | Parser+Router — extracts clinical entities AND MBS categories in one Sonnet call |
| `[x]` | `src/agents/_coder.py` | Shared Coder logic — prompt, formatting, output parsing |
| `[x]` | `src/agents/coder_haiku.py` | Fast coder (Haiku, max 800 output tokens) |
| `[x]` | `src/agents/coder_sonnet.py` | Escalation coder (Sonnet, max 1200 output tokens), runs when Haiku confidence < 0.9 |

---

### Cache

| Status | Module | Description |
|--------|--------|-------------|
| `[x]` | `src/cache/normalise.py` | Normalises clinical entities for stable cache keys |
| `[x]` | `src/cache/redis_cache.py` | Two-level cache: exact hash + similarity lookup |

---

### Queue & Worker

| Status | Module | Description |
|--------|--------|-------------|
| `[x]` | `src/queue/tasks.py` | ARQ job: parse → retrieve → rerank → code → validate → audit → cache |
| `[x]` | `src/queue/worker.py` | Stateless ARQ worker entrypoint (max_jobs=1) |

---

### API

| Status | Module | Description |
|--------|--------|-------------|
| `[x]` | `api/app.py` | FastAPI app with lifespan resource management |
| `[x]` | `api/routes/notes.py` | `POST /notes`, `GET /jobs/{id}` |
| `[x]` | `api/routes/jobs.py` | `GET /jobs` |
| `[x]` | `api/routes/health.py` | `GET /health` |

---

### Models & Config

| Status | Module | Description |
|--------|--------|-------------|
| `[x]` | `src/models/schemas.py` | Pydantic models: `ClinicalEntities`, `MBSItem`, `CodedItem`, `CodingResult` |
| `[x]` | `src/config/settings.py` | Environment config via pydantic-settings |

---

## Request Flow (runtime)

```
POST /notes (clinical note text)
    │
    ▼
ARQ queue
    │
    ▼
Worker picks up job
    │
    ├─ Cache lookup (Redis) ──hit──► return cached CodingResult
    │
    ▼ miss
Parser+Router (Sonnet)
    Extracts: ClinicalEntities + mbs_categories
    One call — parsing and routing are combined
    │
    ▼
Retriever
    Query = diagnoses + procedures (not raw note)
    Semantic search filtered by mbs_categories → top-20
    │
    ▼
Reranker (local cross-encoder)
    top-20 → top-8
    │
    ▼
Coder Haiku
    Selects items from top-8, returns CodedItem list with confidence
    │
    ├─ all confidence ≥ 0.9 ──────────────────────────────────┐
    │                                                          │
    ▼ any confidence < 0.9                                     │
Coder Sonnet (escalation)                                      │
    Re-scores same candidates                                  │
    │                                                          │
    ▼◄─────────────────────────────────────────────────────────┘
Validator (rules engine)
    Checks co-claiming, time thresholds, duplicates
    │
    ├─ violation found ──► status=flagged, include violation in result
    │
    ▼ clean
confidence ≥ 0.85 for all items?
    │
    ├─ no  ──► status=flagged (deferred review)
    │
    ▼ yes
Write audit log (Postgres)
Cache result (Redis)
Return CodingResult (status=done)
```

---

## Infrastructure

| Service | Image | Port |
|---------|-------|------|
| Postgres + pgvector | `pgvector/pgvector:pg17` | 5432 |
| Redis | `redis:7-alpine` | 6379 |

Both run via `docker compose up -d`.

---

## Key Constraints (from CLAUDE.md)

- Validator is always code, never LLM
- LLM never invents codes — always selects from retrieved candidates
- Enrichment is build-time only, never query-time
- Every coding event writes a full audit record
- Haiku first, Sonnet only on escalation (confidence < 0.9 on any item)
- Max 8 candidates passed to Coder
- Raw clinical note never passed beyond Parser
- No PHI in audit log
