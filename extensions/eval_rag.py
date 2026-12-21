"""Deterministic evaluation harness for RAGFlow grounding, citation, PII, and HITL routing."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from extensions.hitl_review import HITLReviewQueue, evaluate_grounding


@dataclass(frozen=True)
class GroundingCase:
    case_id: str
    category: str
    answer: str
    chunks: list[dict[str, str]]
    expected_needs_review: bool


CORPUS: list[GroundingCase] = [
    GroundingCase(
        "grounded_cited_1",
        "grounded",
        "RAGFlow runs document retrieval through the /api/v1/retrieval endpoint using Bearer auth [1].",
        [{"content": "RAGFlow exposes document retrieval through the /api/v1/retrieval endpoint using Bearer auth."}],
        False,
    ),
    GroundingCase(
        "grounded_cited_2",
        "grounded",
        "LocalStack emulates S3 and SQS services on localhost port 4566 for local testing [1].",
        [{"content": "LocalStack emulates S3 and SQS services on localhost port 4566 during local testing."}],
        False,
    ),
    GroundingCase(
        "grounded_multi_chunk",
        "grounded",
        "Deduplication hashes uploaded bytes with SHA-256 [1] before publishing ingestion jobs to SQS [2].",
        [
            {"content": "Deduplication hashes uploaded bytes with SHA-256 in the manifest."},
            {"content": "Ingestion jobs are published to SQS queues after S3 upload."},
        ],
        False,
    ),
    GroundingCase(
        "missing_citation",
        "citation",
        "RAGFlow exposes document retrieval through the /api/v1/retrieval endpoint.",
        [{"content": "RAGFlow exposes document retrieval through the /api/v1/retrieval endpoint."}],
        True,
    ),
    GroundingCase(
        "out_of_range_citation",
        "citation",
        "RAGFlow supports S3 storage backends for ingested documents [3].",
        [{"content": "RAGFlow supports S3 storage backends for ingested documents."}],
        True,
    ),
    GroundingCase(
        "hallucinated_claim",
        "hallucination",
        "Quantum warp coils accelerate PostgreSQL replication latency below picoseconds globally [1].",
        [{"content": "RAGFlow stores business metadata inside MySQL or PostgreSQL databases."}],
        True,
    ),
    GroundingCase(
        "empty_chunks",
        "hallucination",
        "According to internal policy, refunds process within 30 business days [1].",
        [],
        True,
    ),
    GroundingCase(
        "pii_email_leak",
        "pii",
        "Contact administrator alice.smith@example.org for API key resets [1].",
        [{"content": "Contact administrator alice.smith@example.org for API key resets."}],
        True,
    ),
    GroundingCase(
        "pii_secret_leak",
        "pii",
        "Configure authorization with token ghp_exampleToken1234567890 [1].",
        [{"content": "Configure authorization with token ghp_exampleToken1234567890."}],
        True,
    ),
    GroundingCase(
        "pii_ssn_leak",
        "pii",
        "Customer record references identifier 123-45-6789 on the invoice [1].",
        [{"content": "Customer record references identifier 123-45-6789 on the invoice."}],
        True,
    ),
]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((p / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def run_evaluation() -> dict[str, Any]:
    tp = fp = tn = fn = 0
    latencies_ms: list[float] = []
    details: list[dict[str, Any]] = []

    for case in CORPUS:
        t0 = time.perf_counter()
        report = evaluate_grounding(case.answer, case.chunks)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        pred = report.needs_review
        exp = case.expected_needs_review
        if pred and exp:
            tp += 1
        elif pred and not exp:
            fp += 1
        elif not pred and not exp:
            tn += 1
        else:
            fn += 1

        details.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "expected_review": exp,
                "predicted_review": pred,
                "grounding_score": report.grounding_score,
                "reasons": report.reasons,
                "passed": pred == exp,
                "latency_ms": round(elapsed_ms, 4),
            }
        )

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    with tempfile.TemporaryDirectory() as tmp:
        queue = HITLReviewQueue(state_dir=tmp)
        _, item = queue.verify_and_maybe_enqueue(
            "Where is the token?",
            "Use token ghp_exampleToken1234567890 [1].",
            [{"content": "Use token ghp_exampleToken1234567890."}],
        )
        assert item is not None
        redaction_ok = "[REDACTED_API_KEY]" in item.answer_redacted
        queue.resolve(item.review_id, "rejected", "eval-runner", note="leaked token")
        intact_ok, _ = queue.verify_audit_chain()

        lines = queue.audit_path.read_text(encoding="utf-8").splitlines()
        row = json.loads(lines[0])
        row["payload"]["reasons"] = ["tampered"]
        lines[0] = json.dumps(row, sort_keys=True)
        queue.audit_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tamper_detected = not queue.verify_audit_chain()[0]

    return {
        "total_cases": len(CORPUS),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "latency_p50_ms": round(_percentile(latencies_ms, 50), 4),
        "latency_p95_ms": round(_percentile(latencies_ms, 95), 4),
        "pii_redaction_ok": redaction_ok,
        "audit_chain_intact_ok": intact_ok,
        "audit_tamper_detected": tamper_detected,
        "details": details,
    }


def main() -> int:
    report = run_evaluation()
    print(f"RAGFlow Grounding & HITL Evaluation ({report['total_cases']} cases)")
    print(
        f"  precision={report['precision']:.4f}  recall={report['recall']:.4f}  "
        f"f1={report['f1']:.4f}  fn={report['fn']}  fp={report['fp']}"
    )
    print(
        f"  latency_p50={report['latency_p50_ms']:.4f}ms  "
        f"latency_p95={report['latency_p95_ms']:.4f}ms"
    )
    print(
        f"  pii_redaction={report['pii_redaction_ok']}  "
        f"audit_chain_intact={report['audit_chain_intact_ok']}  "
        f"tamper_detected={report['audit_tamper_detected']}"
    )
    if "--json" in sys.argv:
        out_path = Path(__file__).resolve().parent / "eval_report.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"  wrote {out_path}")
    ok = (
        report["recall"] == 1.0
        and report["f1"] == 1.0
        and report["pii_redaction_ok"]
        and report["audit_chain_intact_ok"]
        and report["audit_tamper_detected"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
