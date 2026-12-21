# RAGFlow Extensions

Original engineering layer added in `extensions/` without modifying upstream RAGFlow server code or `docker/docker-compose-base.yml`.

## Components

- `docker-compose.extensions.yml` — Loopback-bound LocalStack (`s3,sqs`, `512m` limit) and optional `ollama` profile (`2g` limit) sized for constrained laptops.
- `localstack_ingest.py` — Zero-dependency SigV4-signed S3 document uploader with SHA-256 manifest deduplication and SQS ingestion queue publishing.
- `ollama_rag_client.py` — Thin stdlib clients for Ollama (`/api/tags`, `/api/embeddings`, `/api/chat`) and upstream RAGFlow `/api/v1` endpoints verified from `sdk/python/ragflow_sdk/` (`/datasets`, `/datasets/{id}/documents`, `/datasets/{id}/chunks`, `/retrieval`).
- `hitl_review.py` — Citation validator, lexical grounding scorer, PII/secret detector & redactor, HITL review queue (`pending -> approved | edited | rejected`), and SHA-256 hash-chained JSONL audit log.
- `mcp_rag_server.py` — Stdio MCP server (JSON-RPC 2.0) exposing grounding verification, review resolution, queue inspection, and backend health checks (`mcp_config.example.json`).
- `eval_rag.py` — Deterministic 10-case evaluation suite covering grounded answers, missing/invalid citations, hallucinations, PII leakage, redaction, p50/p95 latency, and audit tamper detection.

## Verification

```bash
docker compose -f extensions/docker-compose.extensions.yml config -q
python3 -m unittest discover -s extensions/tests -v
python3 extensions/eval_rag.py
```

Note: LocalStack, Ollama, and RAGFlow HTTP contract tests run against local loopback stub servers during CI/constrained-laptop runs so the 8 GB upstream Elasticsearch stack and model weights do not need to be pulled locally.
