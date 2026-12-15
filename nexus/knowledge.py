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
        """Hybrid lexical retrieval: BM25 term matching + exact phrase signal.

        Reciprocal-rank fusion avoids mixing incomparable raw BM25 scores with
        phrase-match scores. Results are diversified to avoid filling the
        context window with chunks from one page.
        """
        terms = list(dict.fromkeys(re.findall(r"[\\w]{2,}", query.casefold(), flags=re.UNICODE)))[:16]
        if not terms:
            return []
        expression = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
        phrase_expression = '"' + " ".join(terms).replace('"', '""') + '"'
        cap = max(1, min(int(limit), 10))
        with self._connect() as db:
            lexical = db.execute("""
                SELECT c.id,c.title,c.source_url,c.content,bm25(chunks_fts) AS rank
                FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                ORDER BY rank LIMIT ?
            """, (expression, cap * 8)).fetchall()
            try:
                phrase = db.execute("""
                    SELECT c.id,c.title,c.source_url,c.content,bm25(chunks_fts) AS rank
                    FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.rowid
                    WHERE chunks_fts MATCH ?
                    ORDER BY rank LIMIT ?
                """, (phrase_expression, cap * 4)).fetchall()
            except sqlite3.OperationalError:
                phrase = []

        fused: dict[int, dict] = {}
        # Reciprocal-rank fusion is robust to score scale differences.
        for method_name, rows in (("bm25", lexical), ("phrase", phrase)):
            for position, row in enumerate(rows, 1):
                item = fused.setdefault(int(row["id"]), {
                    "title": row["title"], "source_url": row["source_url"],
                    "content": row["content"], "retrieval_score": 0.0,
                    "retrieval_methods": [],
                })
                item["retrieval_score"] += 1.0 / (60 + position)
                item["retrieval_methods"].append(method_name)

        ranked = sorted(fused.values(), key=lambda item: item["retrieval_score"], reverse=True)
        selected, deferred, source_counts = [], [], {}
        for item in ranked:
            url = item["source_url"]
            if source_counts.get(url, 0) < 2 and len(selected) < cap:
                selected.append(item)
                source_counts[url] = source_counts.get(url, 0) + 1
            else:
                deferred.append(item)
        selected.extend(deferred[:max(0, cap - len(selected))])
        for item in selected:
            item["retrieval_score"] = round(item["retrieval_score"], 6)
            item["retrieval_methods"] = sorted(set(item["retrieval_methods"]))
        return selected

    def stats(self) -> dict:
        with self._connect() as db:
            chunks = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            sources = db.execute("SELECT COUNT(DISTINCT source_url) FROM chunks").fetchone()[0]
        return {"chunks": chunks, "sources": sources}

    def clear(self) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM chunks")
