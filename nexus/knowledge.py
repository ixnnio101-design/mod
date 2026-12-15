from __future__ import annotations

import hashlib
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "knowledge.sqlite3"


class KnowledgeBase:
    def __init__(self, path: Path = DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS chunks(
                    id INTEGER PRIMARY KEY,
                    source_url TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    digest TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            db.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
                USING fts5(title, content, content='chunks', content_rowid='id', tokenize='unicode61')
            """)
            db.executescript("""
                CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid,title,content) VALUES(new.id,new.title,new.content);
                END;
                CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts,rowid,title,content) VALUES('delete',old.id,old.title,old.content);
                END;
            """)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def split(text: str, size: int = 1200, overlap: int = 180) -> list[str]:
        clean = re.sub(r"\s+", " ", text).strip()
        if not clean:
            return []
        chunks, start = [], 0
        while start < len(clean):
            end = min(len(clean), start + size)
            if end < len(clean):
                boundary = clean.rfind(" ", start + size // 2, end)
                if boundary > start:
                    end = boundary
            part = clean[start:end].strip()
            if part:
                chunks.append(part)
            if end >= len(clean):
                break
            start = max(start + 1, end - overlap)
        return chunks

    def add_document(self, url: str, title: str, text: str) -> int:
        chunks = self.split(text)
        added = 0
        with self._connect() as db:
            for chunk in chunks:
                digest = hashlib.sha256((url + "\0" + chunk).encode("utf-8")).hexdigest()
                cursor = db.execute(
                    "INSERT OR IGNORE INTO chunks(source_url,title,content,digest) VALUES(?,?,?,?)",
                    (url, title[:300], chunk, digest),
                )
                added += cursor.rowcount
        return added

    def search(self, query: str, limit: int = 5) -> list[dict]:
        terms = re.findall(r"[\w]{2,}", query, flags=re.UNICODE)[:12]
        if not terms:
            return []
        expression = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
        with self._connect() as db:
            rows = db.execute("""
                SELECT c.title,c.source_url,c.content,bm25(chunks_fts) AS rank
                FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                ORDER BY rank LIMIT ?
            """, (expression, max(1, min(limit, 10)))).fetchall()
        return [dict(row) for row in rows]

    def stats(self) -> dict:
        with self._connect() as db:
            chunks = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            sources = db.execute("SELECT COUNT(DISTINCT source_url) FROM chunks").fetchone()[0]
        return {"chunks": chunks, "sources": sources}

    def clear(self) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM chunks")
