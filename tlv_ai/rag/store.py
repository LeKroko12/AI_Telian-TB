"""Lokaler Hybrid-RAG-Speicher (SQLite FTS5 BM25 + Vektorähnlichkeit + Reciprocal Rank Fusion)."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tlv_ai.data.cleaning import clean_text, text_sha256
from tlv_ai.data.extractors import extract_path
from tlv_ai.rag.chunker import chunk_document
from tlv_ai.rag.embedder import HybridHasherEmbedder
from tlv_ai.storage.db import Database, utc_now

_FTS_TOKEN_RE = re.compile(r"[0-9A-Za-zÄÖÜäöüß_]{2,}")

_RAG_STOPWORDS = {
    "der", "die", "das", "ein", "eine", "einer", "eines", "einem", "einen", "und", "oder", "aber",
    "ist", "sind", "war", "waren", "bist", "bin", "sein", "was", "wer", "wie", "wo", "wann", "warum",
    "wieso", "welche", "welcher", "welches", "ich", "du", "er", "sie", "es", "wir", "ihr", "mir", "mich",
    "dir", "dich", "mit", "für", "auf", "in", "im", "zu", "zum", "zur", "von", "vom", "den", "dem", "des",
    "kann", "kannst", "können", "hallo", "hi", "hey", "bitte", "danke", "heute", "morgen", "gestern",
    "the", "is", "are", "was", "were", "be", "been", "to", "of", "and", "a", "an", "in", "that",
    "have", "has", "had", "it", "for", "not", "on", "with", "as", "you", "do", "does", "did", "at",
    "this", "but", "by", "from", "what", "who", "how", "where", "when", "why", "today", "hello",
    "my", "your", "can", "could", "would", "about", "there", "their", "they", "them",
}


def extract_query_terms(query: str) -> list[str]:
    """Extrahiert aussagekräftige Suchbegriffe ohne DE/EN-Alltags-Stoppwörter."""
    seen: set[str] = set()
    keywords: list[str] = []
    short_terms: list[str] = []
    for tok in _FTS_TOKEN_RE.findall(query):
        low = tok.lower()
        if low in _RAG_STOPWORDS or low in seen:
            continue
        seen.add(low)
        if len(tok) >= 3:
            keywords.append(tok)
        else:
            short_terms.append(tok)
    if not keywords:
        return []
    return keywords + short_terms


@dataclass
class RAGSearchResult:
    chunk_id: int
    score: float
    bm25_rank: int | None
    vector_rank: int | None
    collection: str
    title: str
    source_path: str
    content: str
    metadata: dict[str, Any]
    vector_sim: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "score": round(self.score, 5),
            "vector_sim": round(self.vector_sim, 4),
            "bm25_rank": self.bm25_rank,
            "vector_rank": self.vector_rank,
            "collection": self.collection,
            "title": self.title,
            "source_path": self.source_path,
            "content": self.content,
            "metadata": self.metadata,
        }


class RAGStore:
    """Verwaltet Collections, indexiert Dateien/Codebases/PDFs und führt Hybrid-Retrieval aus."""

    def __init__(self, db: Database, *, vector_dim: int = 512) -> None:
        self.db = db
        self.embedder = HybridHasherEmbedder(dim=vector_dim)

    def ensure_collection(self, name: str, description: str = "") -> dict[str, Any]:
        clean_name = name.strip() or "default"
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM rag_collections WHERE name = ?", (clean_name,)).fetchone()
            if row:
                return dict(row)
            cid = str(uuid.uuid4())[:12]
            now = utc_now()
            conn.execute(
                "INSERT INTO rag_collections (id, name, description, created_at) VALUES (?, ?, ?, ?)",
                (cid, clean_name, description, now),
            )
            return {"id": cid, "name": clean_name, "description": description, "created_at": now}

    def list_collections(self) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.name, c.description, c.created_at,
                       COUNT(DISTINCT d.id) AS doc_count,
                       COUNT(ch.id) AS chunk_count
                FROM rag_collections c
                LEFT JOIN rag_documents d ON d.collection_id = c.id
                LEFT JOIN rag_chunks ch ON ch.collection_id = c.id
                GROUP BY c.id
                ORDER BY c.created_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_collection(self, name_or_id: str) -> bool:
        with self.db.connection() as conn:
            cur = conn.execute(
                "DELETE FROM rag_collections WHERE id = ? OR name = ?", (name_or_id, name_or_id)
            )
            return cur.rowcount > 0

    def index_text(
        self,
        collection_name: str,
        *,
        title: str,
        content: str,
        source_path: str = "manual",
        ext: str = ".txt",
    ) -> dict[str, Any]:
        col = self.ensure_collection(collection_name)
        cleaned = clean_text(content)
        if not cleaned:
            return {"indexed": False, "chunks": 0, "reason": "empty"}

        sha = text_sha256(cleaned)
        with self.db.connection() as conn:
            existing = conn.execute(
                "SELECT id, sha256, chunk_count FROM rag_documents WHERE collection_id = ? AND source_path = ?",
                (col["id"], source_path),
            ).fetchone()
            if existing and existing["sha256"] == sha:
                return {"indexed": False, "skipped": True, "chunks": existing["chunk_count"]}
            if existing:
                conn.execute("DELETE FROM rag_documents WHERE id = ?", (existing["id"],))

            chunks = chunk_document(cleaned, source_path=source_path, title=title, ext=ext)
            doc_id = str(uuid.uuid4())[:12]
            conn.execute(
                """
                INSERT INTO rag_documents (id, collection_id, source_path, title, sha256, chunk_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_id, col["id"], source_path, title, sha, len(chunks), utc_now()),
            )
            for ch in chunks:
                vec_blob = self.embedder.to_bytes(self.embedder.embed(ch.content))
                conn.execute(
                    """
                    INSERT INTO rag_chunks (document_id, collection_id, chunk_index, content, metadata_json, vector_blob)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        col["id"],
                        ch.chunk_index,
                        ch.content,
                        json.dumps(ch.metadata, ensure_ascii=False),
                        vec_blob,
                    ),
                )
        return {"indexed": True, "document_id": doc_id, "chunks": len(chunks)}

    def index_path(self, collection_name: str, target_path: str | Path, *, max_files: int = 2000) -> dict[str, Any]:
        docs = extract_path(target_path, max_files=max_files)
        indexed_docs = 0
        skipped_docs = 0
        total_chunks = 0
        for doc in docs:
            res = self.index_text(
                collection_name,
                title=doc.title,
                content=doc.content,
                source_path=doc.source_path,
                ext=doc.ext,
            )
            if res.get("indexed"):
                indexed_docs += 1
                total_chunks += int(res.get("chunks", 0))
            elif res.get("skipped"):
                skipped_docs += 1
        return {
            "collection": collection_name,
            "files_scanned": len(docs),
            "files_indexed": indexed_docs,
            "files_skipped_unchanged": skipped_docs,
            "chunks_added": total_chunks,
        }

    def search(
        self,
        query: str,
        *,
        collection_name: str | None = None,
        top_k: int = 5,
        rrf_k: int = 60,
        min_vector_sim: float = 0.02,
        filter_stopwords: bool = False,
    ) -> list[RAGSearchResult]:
        if not query or not query.strip():
            return []

        tokens = extract_query_terms(query) if filter_stopwords else _FTS_TOKEN_RE.findall(query)
        if filter_stopwords and not tokens:
            return []

        with self.db.connection() as conn:
            col_filter_id: str | None = None
            if collection_name:
                row = conn.execute(
                    "SELECT id FROM rag_collections WHERE name = ? OR id = ?",
                    (collection_name, collection_name),
                ).fetchone()
                if not row:
                    return []
                col_filter_id = row["id"]

            # 1. BM25 via SQLite FTS5
            bm25_ranks: dict[int, int] = {}
            if tokens:
                fts_query = " OR ".join(f'"{t}"' for t in tokens[:12])
                try:
                    if col_filter_id:
                        rows = conn.execute(
                            """
                            SELECT ch.id
                            FROM rag_chunks_fts fts
                            JOIN rag_chunks ch ON ch.id = fts.rowid
                            WHERE rag_chunks_fts MATCH ? AND ch.collection_id = ?
                            ORDER BY bm25(rag_chunks_fts) ASC
                            LIMIT ?
                            """,
                            (fts_query, col_filter_id, max(top_k * 5, 30)),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            """
                            SELECT ch.id
                            FROM rag_chunks_fts fts
                            JOIN rag_chunks ch ON ch.id = fts.rowid
                            WHERE rag_chunks_fts MATCH ?
                            ORDER BY bm25(rag_chunks_fts) ASC
                            LIMIT ?
                            """,
                            (fts_query, max(top_k * 5, 30)),
                        ).fetchall()
                    for rank_idx, r in enumerate(rows, start=1):
                        bm25_ranks[int(r["id"])] = rank_idx
                except Exception:
                    pass

            # 2. Vektor-Suche (Feature-Hashed Char/Word N-Gram Cosine Similarity)
            q_vec = self.embedder.embed(query)
            if col_filter_id:
                chunk_rows = conn.execute(
                    "SELECT id, vector_blob FROM rag_chunks WHERE collection_id = ? AND vector_blob IS NOT NULL",
                    (col_filter_id,),
                ).fetchall()
            else:
                chunk_rows = conn.execute(
                    "SELECT id, vector_blob FROM rag_chunks WHERE vector_blob IS NOT NULL"
                ).fetchall()

            vector_ranks: dict[int, int] = {}
            sim_by_id: dict[int, float] = {}
            if chunk_rows and float(np.linalg.norm(q_vec)) > 1e-8:
                ids = [int(r["id"]) for r in chunk_rows]
                mat = np.vstack([self.embedder.from_bytes(r["vector_blob"]) for r in chunk_rows])
                sims = mat @ q_vec
                for idx_i, chunk_id in enumerate(ids):
                    sim_by_id[chunk_id] = float(sims[idx_i])
                k_vec = min(len(ids), max(top_k * 5, 30))
                top_idx = np.argpartition(-sims, k_vec - 1)[:k_vec]
                top_idx = top_idx[np.argsort(-sims[top_idx])]
                for rank_idx, i in enumerate(top_idx, start=1):
                    if float(sims[i]) >= min_vector_sim:
                        vector_ranks[ids[int(i)]] = rank_idx

            # 3. Reciprocal Rank Fusion (RRF)
            candidate_ids = set(bm25_ranks.keys()) | set(vector_ranks.keys())
            if not candidate_ids:
                return []

            scored: list[tuple[float, int]] = []
            for cid in candidate_ids:
                score = 0.0
                if cid in bm25_ranks:
                    score += 1.0 / (rrf_k + bm25_ranks[cid])
                if cid in vector_ranks:
                    score += 1.0 / (rrf_k + vector_ranks[cid])
                scored.append((score, cid))
            scored.sort(key=lambda x: x[0], reverse=True)
            top_scored = scored[:top_k]

            placeholders = ",".join("?" for _ in top_scored)
            meta_rows = conn.execute(
                f"""
                SELECT ch.id, ch.content, ch.metadata_json, d.title, d.source_path, c.name AS collection_name
                FROM rag_chunks ch
                JOIN rag_documents d ON d.id = ch.document_id
                JOIN rag_collections c ON c.id = ch.collection_id
                WHERE ch.id IN ({placeholders})
                """,
                [cid for _, cid in top_scored],
            ).fetchall()
            meta_map = {int(r["id"]): r for r in meta_rows}

            results: list[RAGSearchResult] = []
            for score, cid in top_scored:
                r = meta_map.get(cid)
                if not r:
                    continue
                results.append(
                    RAGSearchResult(
                        chunk_id=cid,
                        score=score,
                        bm25_rank=bm25_ranks.get(cid),
                        vector_rank=vector_ranks.get(cid),
                        collection=r["collection_name"],
                        title=r["title"],
                        source_path=r["source_path"],
                        content=r["content"],
                        metadata=json.loads(r["metadata_json"] or "{}"),
                        vector_sim=sim_by_id.get(cid, 0.0),
                    )
                )
            return results

    @staticmethod
    def format_context(results: list[RAGSearchResult], max_chars: int = 2800) -> str:
        if not results:
            return ""
        parts: list[str] = []
        used = 0
        for idx, res in enumerate(results, start=1):
            lines_info = ""
            if "start_line" in res.metadata and "end_line" in res.metadata:
                lines_info = f" (Zeilen {res.metadata['start_line']}-{res.metadata['end_line']})"
            header = f"[Quelle {idx}: {res.title}{lines_info}]\n"
            body = res.content.strip()
            block = header + body
            if used + len(block) > max_chars and parts:
                break
            parts.append(block)
            used += len(block) + 2
        return "\n\n".join(parts)
