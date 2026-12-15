from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "finetuning" / "curation.sqlite3"


class DatasetCuration:
    """Stores model-drafted training candidates separately from approved examples."""

    def __init__(self, path: Path = DB_PATH):
        self.path = Path(path)
        self.review_lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS candidates(
                    id INTEGER PRIMARY KEY,
                    prompt TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    sources_json TEXT NOT NULL,
                    digest TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK(status IN ('pending','approved','rejected')),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    reviewed_at TEXT
                )
            """)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _clean(prompt: str, answer: str) -> tuple[str, str]:
        prompt, answer = prompt.strip(), answer.strip()
        if len(prompt) < 3 or len(answer) < 2:
            raise ValueError("Запрос и ответ должны содержать достаточно текста.")
        if len(prompt) > 8000 or len(answer) > 12000:
            raise ValueError("Пример превышает допустимую длину.")
        return prompt, answer

    def add(self, prompt: str, answer: str, sources: list[dict[str, str]]) -> dict[str, Any]:
        prompt, answer = self._clean(prompt, answer)
        if not sources:
            raise ValueError("У кандидата должен быть хотя бы один источник.")
        safe_sources = [
            {"title": str(s.get("title", ""))[:300], "url": str(s.get("url", ""))[:2000],
             "evidence": str(s.get("evidence", ""))[:1800]}
            for s in sources[:8] if s.get("url") and s.get("evidence")
        ]
        if not safe_sources:
            raise ValueError("Не найдены проверяемые выдержки из источников.")
        digest = hashlib.sha256((prompt.casefold() + "\\0" + answer.casefold()).encode()).hexdigest()
        with self._connect() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO candidates(prompt,answer,sources_json,digest) VALUES(?,?,?,?)",
                (prompt, answer, json.dumps(safe_sources, ensure_ascii=False), digest),
            )
            row = db.execute("SELECT * FROM candidates WHERE digest=?", (digest,)).fetchone()
        return {"added": cur.rowcount == 1, "candidate": self._row(row)}

    @staticmethod
    def _row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"], "prompt": row["prompt"], "answer": row["answer"],
            "sources": json.loads(row["sources_json"]), "status": row["status"],
            "created_at": row["created_at"],
        }

    def list(self, status: str = "pending", limit: int = 100) -> list[dict[str, Any]]:
        if status not in {"pending", "approved", "rejected", "all"}:
            raise ValueError("Неизвестный статус.")
        with self._connect() as db:
            if status == "all":
                rows = db.execute("SELECT * FROM candidates ORDER BY id DESC LIMIT ?", (min(limit, 200),)).fetchall()
            else:
                rows = db.execute("SELECT * FROM candidates WHERE status=? ORDER BY id DESC LIMIT ?", (status, min(limit, 200))).fetchall()
        return [self._row(row) for row in rows]

    def get(self, candidate_id: int) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM candidates WHERE id=?", (candidate_id,)).fetchone()
        return self._row(row) if row else None

    def edit(self, candidate_id: int, prompt: str, answer: str) -> dict[str, Any]:
        prompt, answer = self._clean(prompt, answer)
        digest = hashlib.sha256((prompt.casefold() + "\\0" + answer.casefold()).encode()).hexdigest()
        with self._connect() as db:
            row = db.execute("SELECT status FROM candidates WHERE id=?", (candidate_id,)).fetchone()
            if not row:
                raise KeyError("Кандидат не найден.")
            if row["status"] != "pending":
                raise ValueError("Можно редактировать только ожидающие проверки кандидаты.")
            duplicate = db.execute("SELECT id FROM candidates WHERE digest=? AND id<>?", (digest, candidate_id)).fetchone()
            if duplicate:
                raise ValueError("Такой пример уже существует.")
            db.execute("UPDATE candidates SET prompt=?,answer=?,digest=? WHERE id=?", (prompt, answer, digest, candidate_id))
        return self.get(candidate_id)

    def set_status(self, candidate_id: int, status: str) -> dict[str, Any]:
        if status not in {"approved", "rejected"}:
            raise ValueError("Недопустимый статус.")
        with self._connect() as db:
            cur = db.execute(
                "UPDATE candidates SET status=?,reviewed_at=CURRENT_TIMESTAMP WHERE id=? AND status='pending'",
                (status, candidate_id),
            )
            if cur.rowcount != 1:
                raise KeyError("Кандидат не найден или уже проверен.")
        return self.get(candidate_id)

    def stats(self) -> dict[str, int]:
        with self._connect() as db:
            rows = db.execute("SELECT status,COUNT(*) AS n FROM candidates GROUP BY status").fetchall()
        result = {"pending": 0, "approved": 0, "rejected": 0}
        result.update({r["status"]: r["n"] for r in rows})
        return result


curation = DatasetCuration()
