"""Clients for local Ollama models and upstream RAGFlow REST API (/api/v1)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class OllamaRAGClient:
    """Thin stdlib client for Ollama health, model discovery, embeddings, and chat."""

    def __init__(
        self,
        base_url: str | None = None,
        embed_model: str | None = None,
        chat_model: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.embed_model = embed_model or os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        self.chat_model = chat_model or os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:3b")
        self.timeout_s = timeout_s

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama POST {path} failed ({exc.code}): {detail}") from exc

    def health(self) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [m["name"] for m in data.get("models", []) if "name" in m]
            return {"ok": True, "base_url": self.base_url, "models": models}
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            return {"ok": False, "base_url": self.base_url, "error": str(exc)}

    def embed(self, text: str) -> list[float]:
        data = self._post_json("/api/embeddings", {"model": self.embed_model, "prompt": text})
        vector = data.get("embedding")
        if not isinstance(vector, list):
            raise RuntimeError("Ollama /api/embeddings response missing 'embedding' list")
        return [float(x) for x in vector]

    def generate_grounded_answer(self, question: str, chunks: list[dict[str, Any]]) -> str:
        context_lines = [
            f"[{i}] ({c.get('document_name', 'doc')}) {c.get('content', '')}"
            for i, c in enumerate(chunks, start=1)
        ]
        system = (
            "Answer using ONLY the provided numbered context chunks. "
            "Cite supporting chunk numbers like [1]. If insufficient context exists, say you do not know."
        )
        user = f"Context:\n" + "\n".join(context_lines) + f"\n\nQuestion: {question}"
        data = self._post_json(
            "/api/chat",
            {
                "model": self.chat_model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "stream": False,
                "options": {"temperature": 0.0},
            },
        )
        return str(data["message"]["content"])


class RAGFlowAPIClient:
    """Minimal wrapper over upstream RAGFlow /api/v1 endpoints verified from ragflow_sdk."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        version: str = "v1",
        timeout_s: float = 15.0,
    ) -> None:
        self.base_url = (base_url or os.getenv("RAGFLOW_BASE_URL", "http://127.0.0.1:9380")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv("RAGFLOW_API_KEY", "")
        self.api_url = f"{self.base_url}/api/{version}"
        self.timeout_s = timeout_s

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.api_url}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"RAGFlow {method} {path} failed ({exc.code}): {detail}") from exc

    def health(self) -> dict[str, Any]:
        try:
            res = self.list_datasets(page=1, page_size=1)
            return {"ok": res.get("code", 0) == 0, "base_url": self.base_url, "response_code": res.get("code")}
        except (urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
            return {"ok": False, "base_url": self.base_url, "error": str(exc)}

    def list_datasets(self, page: int = 1, page_size: int = 30) -> dict[str, Any]:
        return self._request("GET", "/datasets", params={"page": page, "page_size": page_size})

    def create_dataset(self, name: str, description: str = "") -> dict[str, Any]:
        return self._request("POST", "/datasets", payload={"name": name, "description": description})

    def list_documents(self, dataset_id: str, page: int = 1, page_size: int = 30) -> dict[str, Any]:
        return self._request("GET", f"/datasets/{dataset_id}/documents", params={"page": page, "page_size": page_size})

    def trigger_parse(self, dataset_id: str, document_ids: list[str]) -> dict[str, Any]:
        return self._request("POST", f"/datasets/{dataset_id}/chunks", payload={"document_ids": document_ids})

    def retrieve(
        self,
        question: str,
        dataset_ids: list[str],
        top_k: int = 5,
        similarity_threshold: float = 0.2,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/retrieval",
            payload={
                "question": question,
                "dataset_ids": dataset_ids,
                "top_k": top_k,
                "similarity_threshold": similarity_threshold,
            },
        )
