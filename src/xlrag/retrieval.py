"""Multilingual encoder adapter and normalized cosine FAISS retrieval."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np


def pool_last_hidden_state(last_hidden_state: Any, attention_mask: Any, pooling: str) -> Any:
    """Apply the dense pooling rule used by the configured encoder family."""
    if pooling == "cls":
        return last_hidden_state[:, 0]
    if pooling == "masked_mean":
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        return (last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    raise ValueError(f"Unsupported pooling mode: {pooling}")


@dataclass
class SearchResult:
    candidates: list[dict[str, Any]]
    latency_ms: float


class TransformerEncoder:
    def __init__(self, model_name: str, revision: str = "main", batch_size: int = 16):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.model_name = model_name
        self.revision = revision
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.model = AutoModel.from_pretrained(model_name, revision=revision).to(self.device).eval()
        self.batch_size = batch_size
        self.prefix_query = model_name.startswith("intfloat/multilingual-e5")
        self.pooling = "cls" if "bge-m3" in model_name.lower() else "masked_mean"

    def encode(self, texts: list[str], role: str) -> np.ndarray:
        if role not in {"query", "passage"}:
            raise ValueError("role must be query or passage")
        prefix = f"{role}: " if self.prefix_query else ""
        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [prefix + text for text in texts[start : start + self.batch_size]]
            inputs = self.tokenizer(batch, padding=True, truncation=False, return_tensors="pt")
            if int(inputs["input_ids"].shape[1]) > 512:
                raise ValueError("An encoder input exceeds the shared 512-token limit; reduce chunk_words or shorten the query")
            inputs = inputs.to(self.device)
            with self.torch.inference_mode():
                output = self.model(**inputs)
                # BGE-M3 uses the first-token ([CLS]) vector; multilingual E5 uses
                # attention-mask-aware average pooling.
                pooled = pool_last_hidden_state(output.last_hidden_state, inputs["attention_mask"], self.pooling)
                pooled = self.torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.append(pooled.detach().cpu().numpy().astype("float32"))
        return np.concatenate(vectors, axis=0) if vectors else np.zeros((0, self.model.config.hidden_size), dtype="float32")


class DenseIndex:
    def __init__(self, passages: list[dict[str, Any]], embeddings: np.ndarray):
        import faiss

        if len(passages) != len(embeddings):
            raise ValueError("passage/embedding row count mismatch")
        if len(passages) == 0:
            raise ValueError("cannot build FAISS index with no passages")
        self.passages = passages
        self.faiss = faiss
        self.embeddings = np.asarray(embeddings, dtype="float32")
        self.faiss.normalize_L2(self.embeddings)
        self.index = self.faiss.IndexFlatIP(self.embeddings.shape[1])
        self.index.add(self.embeddings)

    def search(self, query_embedding: np.ndarray, top_n: int) -> SearchResult:
        vector = np.asarray(query_embedding, dtype="float32").reshape(1, -1).copy()
        self.faiss.normalize_L2(vector)
        start = time.perf_counter()
        scores, indices = self.index.search(vector, min(top_n, len(self.passages)))
        latency = (time.perf_counter() - start) * 1000.0
        candidates = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            candidates.append({**self.passages[int(index)], "score": float(score)})
        return SearchResult(candidates, latency)

    def save(self, path: str) -> None:
        self.faiss.write_index(self.index, path)

