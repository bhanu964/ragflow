"""Human-in-the-Loop (HITL) grounding verification and review queue for RAG answers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
_CITATION_RE = re.compile(r"\[(\d+)\]")
_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "api_key": re.compile(r"\b(?:sk|ghp|AKIA)[A-Za-z0-9_-]{8,}\b"),
}
_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "into", "about", "using",
    "use", "used", "your", "our", "they", "their", "them", "then", "than", "also",
}


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS}


def detect_pii(text: str) -> list[str]:
    return [label for label, pat in _PII_PATTERNS.items() if pat.search(text)]


def redact_pii(text: str) -> str:
    redacted = text
    for label, pat in _PII_PATTERNS.items():
        redacted = pat.sub(f"[REDACTED_{label.upper()}]", redacted)
    return redacted


@dataclass(frozen=True)
class GroundingReport:
    grounding_score: float
    citations_found: list[int]
    invalid_citations: list[int]
    pii_flags: list[str]
    needs_review: bool
    reasons: list[str]


@dataclass
class ReviewItem:
    review_id: str
    question: str
    answer_redacted: str
    citations: list[int]
    grounding_score: float
    pii_flags: list[str]
    reasons: list[str]
    status: str  # pending | approved | edited | rejected
    created_at: float
    reviewer: str | None = None
    edited_answer: str | None = None
    note: str | None = None
    resolved_at: float | None = None


@dataclass
class AuditRecord:
    seq: int
    timestamp: float
    event_type: str
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str = field(default="")

    def compute_hash(self) -> str:
        body = json.dumps(
            {
                "seq": self.seq,
                "timestamp": self.timestamp,
                "event_type": self.event_type,
                "payload": self.payload,
                "prev_hash": self.prev_hash,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(body).hexdigest()


def evaluate_grounding(
    answer: str,
    chunks: list[dict[str, Any]],
    min_grounding_score: float = 0.35,
    require_citations: bool = True,
) -> GroundingReport:
    """Assess whether an answer is supported by retrieved chunks and free of leaked PII."""
    citations = sorted({int(m) for m in _CITATION_RE.findall(answer)})
    invalid = [c for c in citations if c < 1 or c > len(chunks)]
    pii_flags = detect_pii(answer)

    chunk_tokens: set[str] = set()
    for ch in chunks:
        chunk_tokens.update(_content_tokens(str(ch.get("content", ""))))
    answer_tokens = _content_tokens(answer)
    score = (len(answer_tokens & chunk_tokens) / len(answer_tokens)) if answer_tokens else 0.0

    reasons: list[str] = []
    if not chunks:
        reasons.append("no source chunks provided")
    if require_citations and not citations:
        reasons.append("answer lacks inline chunk citations")
    if invalid:
        reasons.append(f"invalid citation index(es): {invalid}")
    if score < min_grounding_score:
        reasons.append(f"lexical grounding score {score:.2f} below threshold {min_grounding_score:.2f}")
    if pii_flags:
        reasons.append(f"potential PII/secret detected: {', '.join(pii_flags)}")

    return GroundingReport(
        grounding_score=round(score, 4),
        citations_found=citations,
        invalid_citations=invalid,
        pii_flags=pii_flags,
        needs_review=bool(reasons),
        reasons=reasons,
    )


class HITLReviewQueue:
    """Stores pending RAG answer reviews and a SHA-256 hash-chained audit trail."""

    GENESIS_HASH = "0" * 64

    def __init__(self, state_dir: str | Path | None = None, min_grounding_score: float | None = None) -> None:
        self.state_dir = Path(state_dir or os.getenv("RAGFLOW_HITL_DIR", ".ragflow_hitl"))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.queue_path = self.state_dir / "review_queue.json"
        self.audit_path = self.state_dir / "audit.jsonl"
        self.min_grounding_score = float(
            min_grounding_score
            if min_grounding_score is not None
            else os.getenv("RAGFLOW_MIN_GROUNDING_SCORE", "0.35")
        )

    def _load(self) -> dict[str, ReviewItem]:
        if not self.queue_path.exists():
            return {}
        raw = json.loads(self.queue_path.read_text(encoding="utf-8"))
        return {rid: ReviewItem(**item) for rid, item in raw.items()}

    def _save(self, items: dict[str, ReviewItem]) -> None:
        self.queue_path.write_text(
            json.dumps({rid: asdict(item) for rid, item in items.items()}, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def read_audit_log(self) -> list[dict[str, Any]]:
        if not self.audit_path.exists():
            return []
        lines = [ln for ln in self.audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [json.loads(ln) for ln in lines]

    def _append_audit(self, event_type: str, payload: dict[str, Any]) -> None:
        existing = self.read_audit_log()
        prev_hash = existing[-1]["entry_hash"] if existing else self.GENESIS_HASH
        rec = AuditRecord(
            seq=len(existing) + 1,
            timestamp=time.time(),
            event_type=event_type,
            payload=payload,
            prev_hash=prev_hash,
        )
        rec.entry_hash = rec.compute_hash()
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(rec), sort_keys=True) + "\n")

    def verify_audit_chain(self) -> tuple[bool, str]:
        entries = self.read_audit_log()
        expected_prev = self.GENESIS_HASH
        for idx, entry in enumerate(entries, start=1):
            if entry.get("seq") != idx or entry.get("prev_hash") != expected_prev:
                return False, f"chain break at seq {idx}"
            rec = AuditRecord(
                seq=entry["seq"],
                timestamp=entry["timestamp"],
                event_type=entry["event_type"],
                payload=entry["payload"],
                prev_hash=entry["prev_hash"],
            )
            if entry.get("entry_hash") != rec.compute_hash():
                return False, f"hash mismatch at seq {idx}"
            expected_prev = entry["entry_hash"]
        return True, f"verified {len(entries)} audit record(s)"

    def verify_and_maybe_enqueue(
        self,
        question: str,
        answer: str,
        chunks: list[dict[str, Any]],
    ) -> tuple[GroundingReport, ReviewItem | None]:
        report = evaluate_grounding(answer, chunks, min_grounding_score=self.min_grounding_score)
        if not report.needs_review:
            self._append_audit("auto_approved", {"grounding_score": report.grounding_score})
            return report, None

        item = ReviewItem(
            review_id=f"rev-{uuid.uuid4().hex[:12]}",
            question=question,
            answer_redacted=redact_pii(answer),
            citations=report.citations_found,
            grounding_score=report.grounding_score,
            pii_flags=report.pii_flags,
            reasons=report.reasons,
            status="pending",
            created_at=time.time(),
        )
        items = self._load()
        items[item.review_id] = item
        self._save(items)
        self._append_audit("review_queued", {"review_id": item.review_id, "reasons": item.reasons})
        return report, item

    def resolve(
        self,
        review_id: str,
        decision: str,
        reviewer: str,
        edited_answer: str = "",
        note: str = "",
    ) -> ReviewItem:
        normalized = decision.strip().lower()
        if normalized not in {"approved", "edited", "rejected"}:
            raise ValueError("decision must be 'approved', 'edited', or 'rejected'")
        items = self._load()
        if review_id not in items:
            raise KeyError(f"Unknown review_id: {review_id}")
        item = items[review_id]
        if item.status != "pending":
            raise ValueError(f"Review item {review_id} is already {item.status}")
        if normalized == "edited" and not edited_answer.strip():
            raise ValueError("edited_answer is required when decision='edited'")

        item.status = normalized
        item.reviewer = reviewer
        item.edited_answer = redact_pii(edited_answer) if normalized == "edited" else None
        item.note = note
        item.resolved_at = time.time()
        items[review_id] = item
        self._save(items)
        self._append_audit(
            f"review_{normalized}",
            {"review_id": review_id, "reviewer": reviewer, "note": note},
        )
        return item

    def list_items(self, status: str | None = None) -> list[ReviewItem]:
        items = list(self._load().values())
        if status:
            return [i for i in items if i.status == status]
        return items
