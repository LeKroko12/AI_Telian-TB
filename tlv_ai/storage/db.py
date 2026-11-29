"""Lokale SQLite-Datenbank (WAL-Modus + FTS5) für AI_LM_TLV."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('pretrain', 'sft', 'dpo', 'rag')),
    source_path TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    file_count INTEGER NOT NULL DEFAULT 1,
    byte_size INTEGER NOT NULL DEFAULT 0,
    char_count INTEGER NOT NULL DEFAULT 0,
    token_count INTEGER NOT NULL DEFAULT 0,
    sha256 TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS checkpoints (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    stage TEXT NOT NULL CHECK(stage IN ('init', 'pretrain', 'sft', 'lora', 'dpo', 'quantized', 'merged')),
    preset TEXT NOT NULL,
    path TEXT NOT NULL,
    tokenizer_path TEXT NOT NULL,
    parent_id TEXT,
    param_count INTEGER NOT NULL DEFAULT 0,
    step INTEGER NOT NULL DEFAULT 0,
    train_loss REAL,
    val_loss REAL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_runs (
    id TEXT PRIMARY KEY,
    stage TEXT NOT NULL CHECK(stage IN ('pretrain', 'sft', 'lora', 'dpo')),
    status TEXT NOT NULL CHECK(status IN ('queued', 'running', 'completed', 'stopped', 'failed')),
    preset TEXT NOT NULL,
    config_json TEXT NOT NULL DEFAULT '{}',
    checkpoint_id TEXT,
    current_step INTEGER NOT NULL DEFAULT 0,
    total_steps INTEGER NOT NULL DEFAULT 0,
    last_train_loss REAL,
    last_val_loss REAL,
    error_message TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS training_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES training_runs(id) ON DELETE CASCADE,
    step INTEGER NOT NULL,
    train_loss REAL,
    val_loss REAL,
    perplexity REAL,
    lr REAL,
    tokens_per_sec REAL,
    vram_gb REAL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_metrics_run_step ON training_metrics(run_id, step);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'chat',
    checkpoint_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    thought TEXT,
    tool_events_json TEXT NOT NULL DEFAULT '[]',
    rag_sources_json TEXT NOT NULL DEFAULT '[]',
    feedback INTEGER DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, created_at);

CREATE TABLE IF NOT EXISTS dpo_pairs (
    id TEXT PRIMARY KEY,
    prompt TEXT NOT NULL,
    chosen TEXT NOT NULL,
    rejected TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'ui_feedback',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rag_collections (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rag_documents (
    id TEXT PRIMARY KEY,
    collection_id TEXT NOT NULL REFERENCES rag_collections(id) ON DELETE CASCADE,
    source_path TEXT NOT NULL,
    title TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rag_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
    collection_id TEXT NOT NULL REFERENCES rag_collections(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    vector_blob BLOB
);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_col ON rag_chunks(collection_id);

CREATE VIRTUAL TABLE IF NOT EXISTS rag_chunks_fts USING fts5(
    content,
    content='rag_chunks',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS rag_chunks_ai AFTER INSERT ON rag_chunks BEGIN
    INSERT INTO rag_chunks_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS rag_chunks_ad AFTER DELETE ON rag_chunks BEGIN
    INSERT INTO rag_chunks_fts(rag_chunks_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    key TEXT NOT NULL,
    content TEXT NOT NULL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);
"""


class Database:
    """Thread-sicherer SQLite-Wrapper für sämtliche Metadaten und RAG-Indizes."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(SCHEMA_SQL)
                conn.commit()
            finally:
                conn.close()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    # --- Datasets ---
    def add_dataset(
        self,
        *,
        name: str,
        kind: str,
        source_path: str,
        stored_path: str,
        file_count: int = 1,
        byte_size: int = 0,
        char_count: int = 0,
        token_count: int = 0,
        sha256: str = "",
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        ds_id = str(uuid.uuid4())[:12]
        now = utc_now()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO datasets
                (id, name, kind, source_path, stored_path, file_count, byte_size, char_count, token_count, sha256, tags_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ds_id,
                    name,
                    kind,
                    source_path,
                    stored_path,
                    file_count,
                    byte_size,
                    char_count,
                    token_count,
                    sha256,
                    json.dumps(tags or [], ensure_ascii=False),
                    now,
                ),
            )
        return self.get_dataset(ds_id)  # type: ignore[return-value]

    def get_dataset(self, ds_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (ds_id,)).fetchone()
            return self._row_to_dataset(row) if row else None

    def list_datasets(self, kind: str | None = None) -> list[dict[str, Any]]:
        with self.connection() as conn:
            if kind:
                rows = conn.execute(
                    "SELECT * FROM datasets WHERE kind = ? ORDER BY created_at DESC", (kind,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
            return [self._row_to_dataset(r) for r in rows]

    def update_dataset_tokens(self, ds_id: str, token_count: int) -> None:
        with self.connection() as conn:
            conn.execute("UPDATE datasets SET token_count = ? WHERE id = ?", (token_count, ds_id))

    def delete_dataset(self, ds_id: str) -> bool:
        with self.connection() as conn:
            cur = conn.execute("DELETE FROM datasets WHERE id = ?", (ds_id,))
            return cur.rowcount > 0

    @staticmethod
    def _row_to_dataset(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["tags"] = json.loads(d.pop("tags_json", "[]"))
        return d

    # --- Checkpoints ---
    def register_checkpoint(
        self,
        *,
        name: str,
        stage: str,
        preset: str,
        path: str,
        tokenizer_path: str,
        parent_id: str | None = None,
        param_count: int = 0,
        step: int = 0,
        train_loss: float | None = None,
        val_loss: float | None = None,
        metadata: dict[str, Any] | None = None,
        checkpoint_id: str | None = None,
    ) -> dict[str, Any]:
        ckpt_id = checkpoint_id or str(uuid.uuid4())[:12]
        now = utc_now()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints
                (id, name, stage, preset, path, tokenizer_path, parent_id, param_count, step, train_loss, val_loss, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ckpt_id,
                    name,
                    stage,
                    preset,
                    path,
                    tokenizer_path,
                    parent_id,
                    param_count,
                    step,
                    train_loss,
                    val_loss,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    now,
                ),
            )
        return self.get_checkpoint(ckpt_id)  # type: ignore[return-value]

    def get_checkpoint(self, ckpt_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM checkpoints WHERE id = ?", (ckpt_id,)).fetchone()
            return self._row_to_checkpoint(row) if row else None

    def list_checkpoints(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM checkpoints ORDER BY created_at DESC").fetchall()
            return [self._row_to_checkpoint(r) for r in rows]

    def delete_checkpoint(self, ckpt_id: str) -> bool:
        with self.connection() as conn:
            cur = conn.execute("DELETE FROM checkpoints WHERE id = ?", (ckpt_id,))
            return cur.rowcount > 0

    def relocate_checkpoints(self, checkpoints_dir: Path) -> int:
        """Biegt Checkpoint-Pfade auf ``checkpoints_dir`` um, wenn das Projekt verschoben/installiert wurde."""
        fixed = 0
        with self.connection() as conn:
            rows = conn.execute("SELECT id, path, tokenizer_path FROM checkpoints").fetchall()
            for row in rows:
                old = Path(row["path"])
                if old.exists():
                    continue
                candidate = Path(checkpoints_dir) / old.name
                if not candidate.exists():
                    continue
                tok = Path(row["tokenizer_path"])
                new_tok = candidate / tok.name if tok.parent == old or not tok.exists() else tok
                conn.execute(
                    "UPDATE checkpoints SET path = ?, tokenizer_path = ? WHERE id = ?",
                    (str(candidate), str(new_tok), row["id"]),
                )
                fixed += 1
        return fixed

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["metadata"] = json.loads(d.pop("metadata_json", "{}"))
        return d

    # --- Training Runs & Metrics ---
    def create_training_run(
        self,
        *,
        stage: str,
        preset: str,
        config: dict[str, Any],
        total_steps: int,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        rid = run_id or str(uuid.uuid4())[:12]
        now = utc_now()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO training_runs
                (id, stage, status, preset, config_json, total_steps, started_at)
                VALUES (?, ?, 'running', ?, ?, ?, ?)
                """,
                (rid, stage, preset, json.dumps(config, ensure_ascii=False), total_steps, now),
            )
        return self.get_training_run(rid)  # type: ignore[return-value]

    def update_training_run(
        self,
        run_id: str,
        *,
        status: str | None = None,
        current_step: int | None = None,
        last_train_loss: float | None = None,
        last_val_loss: float | None = None,
        checkpoint_id: str | None = None,
        error_message: str | None = None,
        finished: bool = False,
    ) -> None:
        fields: list[str] = []
        values: list[Any] = []
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if current_step is not None:
            fields.append("current_step = ?")
            values.append(current_step)
        if last_train_loss is not None:
            fields.append("last_train_loss = ?")
            values.append(last_train_loss)
        if last_val_loss is not None:
            fields.append("last_val_loss = ?")
            values.append(last_val_loss)
        if checkpoint_id is not None:
            fields.append("checkpoint_id = ?")
            values.append(checkpoint_id)
        if error_message is not None:
            fields.append("error_message = ?")
            values.append(error_message)
        if finished:
            fields.append("finished_at = ?")
            values.append(utc_now())
        if not fields:
            return
        values.append(run_id)
        with self.connection() as conn:
            conn.execute(f"UPDATE training_runs SET {', '.join(fields)} WHERE id = ?", values)

    def mark_orphaned_runs_stopped(self) -> int:
        """Schließt Läufe ab, die nach einem App-Absturz/-Abbruch noch auf ``running``/``queued`` stehen.

        Nur beim Start aufrufen – dann kann garantiert kein Training aktiv sein.
        """
        now = utc_now()
        with self.connection() as conn:
            cur = conn.execute(
                "UPDATE training_runs SET status = 'stopped', finished_at = COALESCE(finished_at, ?) "
                "WHERE status IN ('running', 'queued')",
                (now,),
            )
            return cur.rowcount

    def add_training_metric(
        self,
        *,
        run_id: str,
        step: int,
        train_loss: float | None = None,
        val_loss: float | None = None,
        perplexity: float | None = None,
        lr: float | None = None,
        tokens_per_sec: float | None = None,
        vram_gb: float | None = None,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO training_metrics
                (run_id, step, train_loss, val_loss, perplexity, lr, tokens_per_sec, vram_gb, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, step, train_loss, val_loss, perplexity, lr, tokens_per_sec, vram_gb, utc_now()),
            )

    def get_training_run(self, run_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM training_runs WHERE id = ?", (run_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["config"] = json.loads(d.pop("config_json", "{}"))
            metrics = conn.execute(
                "SELECT step, train_loss, val_loss, perplexity, lr, tokens_per_sec, vram_gb, created_at "
                "FROM training_metrics WHERE run_id = ? ORDER BY step ASC",
                (run_id,),
            ).fetchall()
            d["metrics"] = [dict(m) for m in metrics]
            return d

    def list_training_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM training_runs ORDER BY started_at DESC LIMIT ?", (limit,)
            ).fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["config"] = json.loads(d.pop("config_json", "{}"))
                result.append(d)
            return result

    # --- Conversations, Messages & DPO Feedback ---
    def create_conversation(self, title: str = "Neuer Chat", mode: str = "chat", checkpoint_id: str | None = None) -> dict[str, Any]:
        cid = str(uuid.uuid4())[:12]
        now = utc_now()
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO conversations (id, title, mode, checkpoint_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (cid, title, mode, checkpoint_id, now, now),
            )
        return self.get_conversation(cid)  # type: ignore[return-value]

    def get_conversation(self, conv_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
            if not row:
                return None
            conv = dict(row)
            msgs = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC", (conv_id,)
            ).fetchall()
            conv["messages"] = [self._row_to_message(m) for m in msgs]
            return conv

    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM conversations ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_conversation(self, conv_id: str) -> bool:
        with self.connection() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            return cur.rowcount > 0

    def rename_conversation(self, conv_id: str, title: str) -> bool:
        with self.connection() as conn:
            cur = conn.execute("UPDATE conversations SET title = ? WHERE id = ?", (title.strip() or "Chat", conv_id))
            return cur.rowcount > 0

    def add_message(
        self,
        *,
        conversation_id: str,
        role: str,
        content: str,
        thought: str | None = None,
        tool_events: list[dict[str, Any]] | None = None,
        rag_sources: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        mid = str(uuid.uuid4())[:12]
        now = utc_now()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO messages
                (id, conversation_id, role, content, thought, tool_events_json, rag_sources_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    conversation_id,
                    role,
                    content,
                    thought,
                    json.dumps(tool_events or [], ensure_ascii=False),
                    json.dumps(rag_sources or [], ensure_ascii=False),
                    now,
                ),
            )
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (mid,)).fetchone()
            return self._row_to_message(row)

    def set_message_feedback(self, message_id: str, feedback: int) -> None:
        with self.connection() as conn:
            conn.execute("UPDATE messages SET feedback = ? WHERE id = ?", (feedback, message_id))

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["tool_events"] = json.loads(d.pop("tool_events_json", "[]"))
        d["rag_sources"] = json.loads(d.pop("rag_sources_json", "[]"))
        return d

    def add_dpo_pair(self, prompt: str, chosen: str, rejected: str, source: str = "ui_feedback") -> dict[str, Any]:
        pid = str(uuid.uuid4())[:12]
        now = utc_now()
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO dpo_pairs (id, prompt, chosen, rejected, source, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (pid, prompt, chosen, rejected, source, now),
            )
            row = conn.execute("SELECT * FROM dpo_pairs WHERE id = ?", (pid,)).fetchone()
            return dict(row)

    def list_dpo_pairs(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM dpo_pairs ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    # --- Memories ---
    def save_memory(self, key: str, content: str, tags: list[str] | None = None) -> dict[str, Any]:
        mid = str(uuid.uuid4())[:12]
        now = utc_now()
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO memories (id, key, content, tags_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (mid, key, content, json.dumps(tags or [], ensure_ascii=False), now),
            )
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone()
            d = dict(row)
            d["tags"] = json.loads(d.pop("tags_json", "[]"))
            return d

    def list_memories(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM memories ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["tags"] = json.loads(d.pop("tags_json", "[]"))
                out.append(d)
            return out


def get_database(db_path: Path) -> Database:
    return Database(db_path)
