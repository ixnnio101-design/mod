from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path

import numpy as np

from nexus.knowledge import KnowledgeBase

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_lock = threading.RLock()


class SemanticIndex:
    """SQLite-backed dense vectors with optional CPU cross-encoder reranking.

    The embedding model is loaded lazily and runs on CPU to avoid consuming the
    small GPU memory budget needed by the chat model.
    """

    def __init__(self, knowledge: KnowledgeBase):
        self.knowledge = knowledge
        self._embedder = None
        self._reranker = None
        self._tokenizer = None
        self._reranker_model = None
        self._error: str | None = None
        with self.knowledge._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS chunk_vectors(
                chunk_id INTEGER PRIMARY KEY,
                model_name TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                FOREIGN KEY(chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
            )""")

    @property
    def model_name(self) -> str:
        return os.getenv("NEXUS_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

    def _load_embedder(self):
        if self._embedder is not None:
            return self._embedder
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
            torch.set_num_threads(min(2, os.cpu_count() or 2))
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModel.from_pretrained(self.model_name)
            model.to("cpu")
            model.eval()
            self._embedder = (tokenizer, model, torch)
            self._error = None
            return self._embedder
        except Exception as exc:
            self._error = str(exc)
            raise RuntimeError(
                "Не удалось загрузить модель семантического поиска. Проверь интернет и зависимости Transformers."
            ) from exc

    def _encode(self, texts: list[str]) -> list[list[float]]:
        tokenizer, model, torch = self._load_embedder()
        encoded = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.inference_mode():
            output = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).expand(output.size()).float()
            pooled = (output * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            vectors = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return vectors.cpu().tolist()

    def index_pending(self, batch_size: int = 64, max_chunks: int = 1000) -> dict:
        batch_size = max(1, min(int(batch_size), 64))
        max_chunks = max(1, min(int(max_chunks), 5000))
        with _lock:
            with self.knowledge._connect() as db:
                rows = db.execute("""SELECT c.id,c.title,c.content FROM chunks c
                    LEFT JOIN chunk_vectors v ON v.chunk_id=c.id
                    WHERE (v.chunk_id IS NULL OR v.model_name != ?) ORDER BY c.id LIMIT ?""", (self.model_name, max_chunks)).fetchall()
            indexed = 0
            for offset in range(0, len(rows), batch_size):
                batch = rows[offset:offset + batch_size]
                texts = [f"{row['title']}\n{row['content']}" for row in batch]
                vectors = self._encode(texts)
                with self.knowledge._connect() as db:
                    db.executemany("""INSERT OR REPLACE INTO chunk_vectors
                        (chunk_id,model_name,vector_json) VALUES(?,?,?)""",
                        [(int(row["id"]), self.model_name, json.dumps(vector))
                         for row, vector in zip(batch, vectors)])
                indexed += len(batch)
            with self.knowledge._connect() as db:
                pending = db.execute("""SELECT COUNT(*) FROM chunks c
                    LEFT JOIN chunk_vectors v ON v.chunk_id=c.id WHERE v.chunk_id IS NULL""").fetchone()[0]
                total = db.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0]
            return {"indexed_now": indexed, "indexed_total": total, "pending": pending,
                    "model": self.model_name, "error": self._error}

    def _rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        if os.getenv("NEXUS_ENABLE_RERANKER", "0").lower() not in {"1", "true", "yes"}:
            return candidates
        try:
            if self._reranker_model is None:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
                name = os.getenv("NEXUS_RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
                torch.set_num_threads(min(2, os.cpu_count() or 2))
                self._tokenizer = AutoTokenizer.from_pretrained(name)
                self._reranker_model = AutoModelForSequenceClassification.from_pretrained(name)
                self._reranker_model.to("cpu")
                self._reranker_model.eval()
            tokenizer, model = self._tokenizer, self._reranker_model
            import torch
            pairs = [(query, item["content"][:1800]) for item in candidates]
            scores = []
            for start in range(0, len(pairs), 8):
                batch = pairs[start:start + 8]
                encoded = tokenizer([p[0] for p in batch], [p[1] for p in batch],
                                    padding=True, truncation=True, max_length=384, return_tensors="pt")
                with torch.inference_mode():
                    logits = model(**encoded).logits.reshape(-1)
                scores.extend(logits.cpu().tolist())
            for item, score in zip(candidates, scores):
                item["rerank_score"] = float(score)
            return sorted(candidates, key=lambda x: x.get("rerank_score", float("-inf")), reverse=True)
        except Exception as exc:
            self._error = f"Reranker unavailable: {exc}"
            return candidates

    def search(self, query: str, limit: int = 5) -> list[dict]:
        query = query.strip()
        if not query:
            return []
        try:
            with self.knowledge._connect() as db:
                rows = db.execute("""SELECT c.title,c.source_url,c.content,v.vector_json
                    FROM chunk_vectors v JOIN chunks c ON c.id=v.chunk_id
                    WHERE v.model_name=?""", (self.model_name,)).fetchall()
            if not rows:
                return self.knowledge.search(query, limit=limit)
            vector = np.asarray(self._encode([query])[0], dtype=np.float32)
            ranked = []
            for row in rows:
                candidate = np.asarray(json.loads(row["vector_json"]), dtype=np.float32)
                score = float(np.dot(vector, candidate))
                ranked.append({"title": row["title"], "source_url": row["source_url"],
                               "content": row["content"], "semantic_score": score})
            ranked.sort(key=lambda x: x["semantic_score"], reverse=True)
            candidates = {}
            cap = max(8, min(30, limit * 4))
            for method, rows in (("dense", ranked[:cap]), ("bm25", self.knowledge.search(query, limit=cap))):
                for position, row in enumerate(rows, 1):
                    key = (row["source_url"], row["content"])
                    item = candidates.setdefault(key, {
                        "title": row["title"], "source_url": row["source_url"],
                        "content": row["content"], "retrieval_score": 0.0,
                        "retrieval_methods": [],
                    })
                    item["retrieval_score"] += 1.0 / (60 + position)
                    item["retrieval_methods"].append(method)
                    if "semantic_score" in row:
                        item["semantic_score"] = row["semantic_score"]
            fused = sorted(candidates.values(), key=lambda x: x["retrieval_score"], reverse=True)
            reranked = self._rerank(query, fused[:cap])
            return reranked[:max(1, min(limit, 10))]
        except Exception:
            # Keep the application usable when the optional embedding model
            # cannot be downloaded or initialized.
            return self.knowledge.search(query, limit=limit)

    def status(self) -> dict:
        with self.knowledge._connect() as db:
            total = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            indexed = db.execute("SELECT COUNT(*) FROM chunk_vectors WHERE model_name=?", (self.model_name,)).fetchone()[0]
        return {
            "available": True, "model": self.model_name, "chunks": total,
            "indexed": indexed, "pending": max(0, total - indexed),
            "reranker_enabled": os.getenv("NEXUS_ENABLE_RERANKER", "0").lower() in {"1", "true", "yes"},
            "reranker_model": os.getenv("NEXUS_RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"),
            "error": self._error,
        }
