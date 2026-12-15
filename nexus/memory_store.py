from __future__ import annotations

import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nexus_memory.sqlite3"


class MemoryStore:
    """Only explicitly saved user memories are retained; no silent profiling."""

    def __init__(self, path: Path = DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS memories(
                id INTEGER PRIMARY KEY, category TEXT NOT NULL DEFAULT 'general',
                content TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )""")
            db.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
                USING fts5(category, content, content='memories', content_rowid='id')""")
            db.executescript("""
                CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                  INSERT INTO memories_fts(rowid,category,content) VALUES(new.id,new.category,new.content);
                END;
                CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                  INSERT INTO memories_fts(memories_fts,rowid,category,content)
                  VALUES('delete',old.id,old.category,old.content);
                END;
            """)
            db.execute("""CREATE TABLE IF NOT EXISTS feedback(
                id INTEGER PRIMARY KEY, rating INTEGER NOT NULL,
                comment TEXT NOT NULL DEFAULT '', task_type TEXT NOT NULL DEFAULT 'general',
                prompt TEXT NOT NULL DEFAULT '', answer TEXT NOT NULL DEFAULT '',
                correction TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )""")
            columns = {row[1] for row in db.execute("PRAGMA table_info(feedback)").fetchall()}
            for name in ("prompt", "answer", "correction"):
                if name not in columns:
                    db.execute(f"ALTER TABLE feedback ADD COLUMN {name} TEXT NOT NULL DEFAULT ''")

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        return db

    def add(self, content: str, category: str = "general") -> dict:
        content, category = content.strip(), category.strip()[:40] or "general"
        if not content or len(content) > 2000:
            raise ValueError("Память должна содержать 1–2000 символов.")
        with self._connect() as db:
            cur = db.execute("INSERT INTO memories(category,content) VALUES(?,?)", (category, content))
            return {"id": cur.lastrowid, "category": category, "content": content}

    def list(self, limit: int = 100) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT id,category,content,created_at FROM memories ORDER BY id DESC LIMIT ?",
                              (max(1, min(limit, 200)),)).fetchall()
        return [dict(row) for row in rows]

    def search(self, query: str, limit: int = 4) -> list[dict]:
        terms = [x for x in query.split() if len(x) > 1][:10]
        if not terms:
            return []
        expression = " OR ".join('"' + x.replace('"', '""') + '"' for x in terms)
        with self._connect() as db:
            rows = db.execute("""SELECT m.id,m.category,m.content FROM memories_fts f
                JOIN memories m ON m.id=f.rowid WHERE memories_fts MATCH ?
                ORDER BY bm25(memories_fts) LIMIT ?""", (expression, max(1, min(limit, 8)))).fetchall()
        return [dict(row) for row in rows]

    def delete(self, memory_id: int) -> bool:
        with self._connect() as db:
            cur = db.execute("DELETE FROM memories WHERE id=?", (memory_id,))
        return cur.rowcount > 0

    def add_feedback(self, rating: int, comment: str = "", task_type: str = "general",
                     prompt: str = "", answer: str = "", correction: str = "") -> dict:
        if rating not in (-1, 1):
            raise ValueError("Оценка должна быть -1 или 1.")
        comment, prompt = comment.strip()[:2000], prompt.strip()[:2000]
        answer, correction = answer.strip()[:5000], correction.strip()[:5000]
        with self._connect() as db:
            cur = db.execute("""INSERT INTO feedback
                (rating,comment,task_type,prompt,answer,correction) VALUES(?,?,?,?,?,?)""",
                (rating, comment, task_type[:40], prompt, answer, correction))
        return {"saved": True, "id": cur.lastrowid}

    def list_feedback(self, limit: int = 100) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("""SELECT id,rating,comment,task_type,prompt,answer,correction,created_at
                FROM feedback WHERE correction != '' ORDER BY id DESC LIMIT ?""",
                (max(1, min(limit, 200)),)).fetchall()
        return [dict(row) for row in rows]

    def get_feedback(self, feedback_id: int) -> dict | None:
        with self._connect() as db:
            row = db.execute("""SELECT id,rating,comment,task_type,prompt,answer,correction
                FROM feedback WHERE id=?""", (feedback_id,)).fetchone()
        return dict(row) if row else None

    def feedback_stats(self) -> dict:
        with self._connect() as db:
            row = db.execute("""SELECT COUNT(*) AS total,
                SUM(CASE WHEN rating=1 THEN 1 ELSE 0 END) AS positive,
                SUM(CASE WHEN rating=-1 THEN 1 ELSE 0 END) AS negative
                FROM feedback""").fetchone()
        return {"total": row["total"], "positive": row["positive"] or 0, "negative": row["negative"] or 0}
