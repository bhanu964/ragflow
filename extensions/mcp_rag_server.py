"""Stdio MCP server exposing RAGFlow grounding verification, HITL review, and backend checks.

Implements standard MCP newline-delimited JSON-RPC 2.0 over stdio with zero third-party dependencies.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from extensions.hitl_review import HITLReviewQueue
from extensions.localstack_ingest import LocalStackIngestPipeline
from extensions.ollama_rag_client import OllamaRAGClient, RAGFlowAPIClient

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "ragflow-hitl-extensions", "version": "0.1.0"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "verify_grounded_answer",
        "description": "Check citations, lexical grounding score, and PII flags for a RAG answer; enqueue for HITL review if flagged.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "answer": {"type": "string"},
                "chunks": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["question", "answer", "chunks"],
        },
    },
    {
        "name": "resolve_review_item",
        "description": "Approve, edit, or reject a queued RAG review item with reviewer attribution.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "review_id": {"type": "string"},
                "decision": {"type": "string", "enum": ["approved", "edited", "rejected"]},
                "reviewer": {"type": "string"},
                "edited_answer": {"type": "string", "default": ""},
                "note": {"type": "string", "default": ""},
            },
            "required": ["review_id", "decision", "reviewer"],
        },
    },
    {
        "name": "list_review_queue",
        "description": "List HITL review queue items and verify audit hash-chain integrity.",
        "inputSchema": {
            "type": "object",
            "properties": {"status": {"type": "string"}},
        },
    },
    {
        "name": "check_rag_backends",
        "description": "Probe RAGFlow API, LocalStack, and Ollama health endpoints.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class RAGMCPServer:
    def __init__(self, state_dir: str | Path | None = None) -> None:
        self.queue = HITLReviewQueue(state_dir=state_dir or os.getenv("RAGFLOW_HITL_DIR", ".ragflow_hitl"))
        self.ingest = LocalStackIngestPipeline()
        self.ollama = OllamaRAGClient()
        self.ragflow = RAGFlowAPIClient()

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        try:
            if name == "verify_grounded_answer":
                report, item = self.queue.verify_and_maybe_enqueue(
                    question=str(arguments["question"]),
                    answer=str(arguments["answer"]),
                    chunks=list(arguments["chunks"]),
                )
                return {
                    "report": asdict(report),
                    "review_item": asdict(item) if item else None,
                }, False

            if name == "resolve_review_item":
                item = self.queue.resolve(
                    review_id=str(arguments["review_id"]),
                    decision=str(arguments["decision"]),
                    reviewer=str(arguments["reviewer"]),
                    edited_answer=str(arguments.get("edited_answer", "")),
                    note=str(arguments.get("note", "")),
                )
                return asdict(item), False

            if name == "list_review_queue":
                status = arguments.get("status")
                valid, msg = self.queue.verify_audit_chain()
                items = [asdict(i) for i in self.queue.list_items(status=str(status) if status else None)]
                return {"chain_valid": valid, "chain_message": msg, "items": items}, False

            if name == "check_rag_backends":
                return {
                    "ragflow": self.ragflow.health(),
                    "localstack": self.ingest.health(),
                    "ollama": self.ollama.health(),
                }, False

            return {"error": f"Unknown tool: {name}"}, True
        except (KeyError, ValueError, RuntimeError) as exc:
            return {"error": str(exc)}, True

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method")
        msg_id = message.get("id")
        params = message.get("params") or {}

        if method == "notifications/initialized":
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
        if method == "tools/call":
            payload, is_error = self._call_tool(params.get("name", ""), params.get("arguments") or {})
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, sort_keys=True)}],
                    "isError": is_error,
                },
            }
        if msg_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def main() -> None:
    server = RAGMCPServer()
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as exc:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}) + "\n")
            sys.stdout.flush()
            continue
        response = server.handle_message(msg)
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
