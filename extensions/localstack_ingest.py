"""Content-addressed document ingestion pipeline for RAGFlow backed by LocalStack S3 + SQS.

Uses only the Python standard library with AWS SigV4 request signing so it works
against LocalStack, AWS S3/SQS, and local HTTP contract test servers without boto3.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import os
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _sigv4_headers(
    method: str,
    url: str,
    service: str,
    region: str,
    access_key: str,
    secret_key: str,
    body: bytes = b"",
    extra_headers: dict[str, str] | None = None,
    now: dt.datetime | None = None,
) -> dict[str, str]:
    parsed = urllib.parse.urlsplit(url)
    timestamp = now or dt.datetime.now(dt.timezone.utc)
    amz_date = timestamp.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = timestamp.strftime("%Y%m%d")
    payload_hash = hashlib.sha256(body).hexdigest()

    headers: dict[str, str] = {
        "host": parsed.netloc,
        "x-amz-date": amz_date,
        "x-amz-content-sha256": payload_hash,
    }
    if extra_headers:
        for k, v in extra_headers.items():
            headers[k.lower()] = v.strip()

    canonical_uri = urllib.parse.quote(parsed.path or "/", safe="/-_.~")
    query_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    canonical_query = "&".join(
        f"{urllib.parse.quote(k, safe='-_.~')}={urllib.parse.quote(v, safe='-_.~')}"
        for k, v in sorted(query_pairs)
    )
    signed_header_names = sorted(headers.keys())
    canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in signed_header_names)
    signed_headers = ";".join(signed_header_names)

    canonical_request = "\n".join(
        [
            method.upper(),
            canonical_uri,
            canonical_query,
            canonical_headers,
            signed_headers,
            payload_hash,
        ]
    )
    scope = f"{date_stamp}/{region}/{service}/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )
    k_date = _hmac_sha256(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, service)
    k_signing = _hmac_sha256(k_service, "aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    headers["authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    return headers


@dataclass(frozen=True)
class IngestConfig:
    endpoint_url: str = "http://127.0.0.1:4566"
    region: str = "us-east-1"
    access_key: str = "test"
    secret_key: str = "test"
    bucket: str = "ragflow-ingest-docs"
    queue_name: str = "ragflow-ingest-jobs"
    manifest_path: str = ".ragflow_hitl/ingest_manifest.json"
    timeout_s: float = 5.0

    @classmethod
    def from_env(cls) -> "IngestConfig":
        state_dir = os.getenv("RAGFLOW_HITL_DIR", ".ragflow_hitl")
        return cls(
            endpoint_url=os.getenv("AWS_ENDPOINT_URL", "http://127.0.0.1:4566").rstrip("/"),
            region=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
            access_key=os.getenv("AWS_ACCESS_KEY_ID", "test"),
            secret_key=os.getenv("AWS_SECRET_ACCESS_KEY", "test"),
            bucket=os.getenv("RAGFLOW_INGEST_BUCKET", "ragflow-ingest-docs"),
            queue_name=os.getenv("RAGFLOW_INGEST_QUEUE", "ragflow-ingest-jobs"),
            manifest_path=str(Path(state_dir) / "ingest_manifest.json"),
        )


def compute_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class LocalStackIngestPipeline:
    """Uploads documents to S3, deduplicates via SHA-256 manifest, and enqueues SQS jobs."""

    def __init__(self, config: IngestConfig | None = None) -> None:
        self.config = config or IngestConfig.from_env()
        self.manifest_file = Path(self.config.manifest_path)
        self.manifest_file.parent.mkdir(parents=True, exist_ok=True)

    def _load_manifest(self) -> dict[str, dict[str, Any]]:
        if not self.manifest_file.exists():
            return {}
        return json.loads(self.manifest_file.read_text(encoding="utf-8"))

    def _save_manifest(self, manifest: dict[str, dict[str, Any]]) -> None:
        self.manifest_file.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    def _request(
        self,
        method: str,
        url: str,
        service: str,
        body: bytes = b"",
        content_type: str | None = None,
    ) -> tuple[int, bytes]:
        extra = {"content-type": content_type} if content_type else None
        headers = _sigv4_headers(
            method=method,
            url=url,
            service=service,
            region=self.config.region,
            access_key=self.config.access_key,
            secret_key=self.config.secret_key,
            body=body,
            extra_headers=extra,
        )
        req = urllib.request.Request(url, data=body if method != "GET" else None, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LocalStack {service} {method} {url} failed ({exc.code}): {detail}") from exc

    def health(self) -> dict[str, Any]:
        url = f"{self.config.endpoint_url}/_localstack/health"
        try:
            with urllib.request.urlopen(url, timeout=self.config.timeout_s) as resp:
                return {"ok": resp.status == 200, "status": resp.status, "body": json.loads(resp.read().decode("utf-8"))}
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            return {"ok": False, "error": str(exc)}

    def ensure_bucket(self) -> None:
        self._request("PUT", f"{self.config.endpoint_url}/{self.config.bucket}", service="s3")

    def _sqs_query(self, params: dict[str, str], url: str | None = None) -> ET.Element:
        target = url or f"{self.config.endpoint_url}/"
        body = urllib.parse.urlencode(params).encode("utf-8")
        _, raw = self._request(
            "POST",
            target,
            service="sqs",
            body=body,
            content_type="application/x-www-form-urlencoded",
        )
        return ET.fromstring(raw.decode("utf-8"))

    def ensure_queue(self) -> str:
        root = self._sqs_query({"Action": "CreateQueue", "QueueName": self.config.queue_name})
        for elem in root.iter():
            if elem.tag.endswith("QueueUrl") and elem.text:
                return elem.text
        raise RuntimeError(f"CreateQueue response missing QueueUrl for {self.config.queue_name}")

    def ingest_bytes(
        self,
        dataset_id: str,
        filename: str,
        content: bytes,
        queue_url: str,
        content_type: str = "text/plain",
    ) -> dict[str, Any]:
        digest = compute_sha256(content)
        manifest = self._load_manifest()
        manifest_key = f"{dataset_id}:{digest}"
        if manifest_key in manifest:
            return {"status": "duplicate_skipped", "sha256": digest, "record": manifest[manifest_key]}

        safe_name = Path(filename).name
        object_key = f"datasets/{dataset_id}/{digest[:12]}-{safe_name}"
        put_url = f"{self.config.endpoint_url}/{self.config.bucket}/{object_key}"
        self._request("PUT", put_url, service="s3", body=content, content_type=content_type)

        job = {
            "dataset_id": dataset_id,
            "filename": safe_name,
            "sha256": digest,
            "size_bytes": len(content),
            "s3_uri": f"s3://{self.config.bucket}/{object_key}",
            "content_type": content_type,
        }
        root = self._sqs_query(
            {"Action": "SendMessage", "MessageBody": json.dumps(job, sort_keys=True)},
            url=queue_url,
        )
        message_id = ""
        for elem in root.iter():
            if elem.tag.endswith("MessageId") and elem.text:
                message_id = elem.text
                break
        if not message_id:
            raise RuntimeError("SendMessage response missing MessageId")

        record = {**job, "message_id": message_id}
        manifest[manifest_key] = record
        self._save_manifest(manifest)
        return {"status": "queued", "sha256": digest, "record": record}
