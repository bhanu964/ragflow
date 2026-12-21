"""Unit and local HTTP/stdio contract tests for RAGFlow extensions."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from extensions.eval_rag import run_evaluation
from extensions.hitl_review import HITLReviewQueue, evaluate_grounding
from extensions.localstack_ingest import IngestConfig, LocalStackIngestPipeline
from extensions.ollama_rag_client import OllamaRAGClient, RAGFlowAPIClient


def _start_stub_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


class LocalStackIngestTests(unittest.TestCase):
    def test_upload_dedupe_and_sqs_enqueue(self) -> None:
        uploads: dict[str, bytes] = {}
        messages: list[str] = []
        holder: dict[str, str] = {}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_PUT(self) -> None:
                assert self.headers.get("Authorization", "").startswith("AWS4-HMAC-SHA256 ")
                length = int(self.headers.get("Content-Length", "0"))
                uploads[self.path] = self.rfile.read(length)
                self.send_response(200)
                self.end_headers()

            def do_POST(self) -> None:
                assert self.headers.get("Authorization", "").startswith("AWS4-HMAC-SHA256 ")
                length = int(self.headers.get("Content-Length", "0"))
                form = parse_qs(self.rfile.read(length).decode("utf-8"))
                action = form.get("Action", [""])[0]
                if action == "CreateQueue":
                    xml = f"<CreateQueueResponse><CreateQueueResult><QueueUrl>{holder['url']}/queue/ingest</QueueUrl></CreateQueueResult></CreateQueueResponse>"
                elif action == "SendMessage":
                    messages.append(form["MessageBody"][0])
                    xml = f"<SendMessageResponse><SendMessageResult><MessageId>m-{len(messages)}</MessageId></SendMessageResult></SendMessageResponse>"
                else:
                    self.send_response(400)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/xml")
                self.end_headers()
                self.wfile.write(xml.encode("utf-8"))

        server, base_url = _start_stub_server(Handler)
        holder["url"] = base_url
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = IngestConfig(endpoint_url=base_url, manifest_path=str(Path(tmp) / "manifest.json"))
                pipe = LocalStackIngestPipeline(cfg)
                pipe.ensure_bucket()
                q_url = pipe.ensure_queue()
                first = pipe.ingest_bytes("ds-1", "guide.txt", b"hello ragflow", q_url)
                second = pipe.ingest_bytes("ds-1", "guide.txt", b"hello ragflow", q_url)
                self.assertEqual(first["status"], "queued")
                self.assertEqual(second["status"], "duplicate_skipped")
                self.assertEqual(len(messages), 1)
                self.assertEqual(json.loads(messages[0])["dataset_id"], "ds-1")
        finally:
            server.shutdown()
            server.server_close()


class OllamaAndRAGFlowClientTests(unittest.TestCase):
    def test_ollama_and_ragflow_api_contracts(self) -> None:
        seen_paths: list[str] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                seen_paths.append(self.path)
                if self.path == "/api/tags":
                    body = {"models": [{"name": "nomic-embed-text"}, {"name": "qwen2.5:3b"}]}
                elif self.path.startswith("/api/v1/datasets?"):
                    assert self.headers.get("Authorization") == "Bearer test-key"
                    body = {"code": 0, "data": [{"id": "ds-1", "name": "docs"}]}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode("utf-8"))

            def do_POST(self) -> None:
                seen_paths.append(self.path)
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                if self.path == "/api/embeddings":
                    body = {"embedding": [0.1, 0.2, 0.3]}
                elif self.path == "/api/chat":
                    body = {"message": {"content": "RAGFlow exposes /api/v1/retrieval [1]."}}
                elif self.path == "/api/v1/retrieval":
                    body = {"code": 0, "data": {"chunks": [{"content": "retrieval doc"}]}}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                payload = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server, base_url = _start_stub_server(Handler)
        try:
            ollama = OllamaRAGClient(base_url=base_url)
            self.assertTrue(ollama.health()["ok"])
            self.assertEqual(ollama.embed("hello"), [0.1, 0.2, 0.3])
            ans = ollama.generate_grounded_answer("endpoint?", [{"document_name": "api.md", "content": "/api/v1/retrieval"}])
            self.assertIn("[1]", ans)

            rf = RAGFlowAPIClient(base_url=base_url, api_key="test-key")
            self.assertTrue(rf.health()["ok"])
            self.assertEqual(rf.retrieve("endpoint?", ["ds-1"])["data"]["chunks"][0]["content"], "retrieval doc")
            self.assertIn("/api/v1/retrieval", seen_paths)
        finally:
            server.shutdown()
            server.server_close()


class HITLReviewAndMCPTests(unittest.TestCase):
    def test_grounding_and_review_queue(self) -> None:
        good = evaluate_grounding(
            "LocalStack runs S3 and SQS locally [1].",
            [{"content": "LocalStack runs S3 and SQS locally on port 4566."}],
        )
        self.assertFalse(good.needs_review)

        with tempfile.TemporaryDirectory() as tmp:
            queue = HITLReviewQueue(state_dir=tmp)
            report, item = queue.verify_and_maybe_enqueue(
                "What email?",
                "Email admin@example.org for access [1].",
                [{"content": "Email admin@example.org for access."}],
            )
            self.assertTrue(report.needs_review)
            assert item is not None
            self.assertIn("[REDACTED_EMAIL]", item.answer_redacted)
            edited = queue.resolve(item.review_id, "edited", "bhanu", edited_answer="Contact the support desk [1].")
            self.assertEqual(edited.status, "edited")
            self.assertTrue(queue.verify_audit_chain()[0])

    def test_mcp_stdio_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {"PATH": "/usr/bin:/bin:/opt/homebrew/bin", "RAGFLOW_HITL_DIR": tmp}
            proc = subprocess.Popen(
                [sys.executable, str(REPO_ROOT / "extensions" / "mcp_rag_server.py")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            assert proc.stdin and proc.stdout

            def send(msg: dict[str, object]) -> dict[str, object]:
                proc.stdin.write(json.dumps(msg) + "\n")
                proc.stdin.flush()
                return json.loads(proc.stdout.readline())

            try:
                init = send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                self.assertEqual(init["result"]["serverInfo"]["name"], "ragflow-hitl-extensions")

                call = send(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "verify_grounded_answer",
                            "arguments": {
                                "question": "What is the key?",
                                "answer": "Use ghp_exampleToken1234567890 [1].",
                                "chunks": [{"content": "key info"}],
                            },
                        },
                    }
                )
                payload = json.loads(call["result"]["content"][0]["text"])
                self.assertTrue(payload["report"]["needs_review"])
                review_id = payload["review_item"]["review_id"]

                resolved = send(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "resolve_review_item",
                            "arguments": {"review_id": review_id, "decision": "rejected", "reviewer": "bhanu"},
                        },
                    }
                )
                self.assertEqual(json.loads(resolved["result"]["content"][0]["text"])["status"], "rejected")

                listed = send({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "list_review_queue", "arguments": {}}})
                data = json.loads(listed["result"]["content"][0]["text"])
                self.assertTrue(data["chain_valid"])
                self.assertEqual(len(data["items"]), 1)
            finally:
                proc.stdin.close()
                proc.wait(timeout=5)
                proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()


class EvalHarnessTests(unittest.TestCase):
    def test_rag_eval_metrics(self) -> None:
        report = run_evaluation()
        self.assertEqual(report["recall"], 1.0)
        self.assertEqual(report["f1"], 1.0)
        self.assertTrue(report["pii_redaction_ok"])
        self.assertTrue(report["audit_chain_intact_ok"])
        self.assertTrue(report["audit_tamper_detected"])


if __name__ == "__main__":
    unittest.main()
