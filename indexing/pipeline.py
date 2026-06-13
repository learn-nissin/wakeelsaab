import os
import sqlite3
import numpy as np
from pathlib import Path
from contracts import ChunkRecord, CorpusType, SectionType

class VectorIndex:
    def __init__(self, db_path: str = "data/indexes/wakeelsaab.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        cursor = self.conn.cursor()
        
        # Standard table for chunks and embeddings
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                corpus TEXT,
                section_type TEXT,
                section_id TEXT,
                heading TEXT,
                text TEXT,
                embedding BLOB
            );
        """)
        
        # FTS5 virtual table for lexical indexing (BM25)
        # Note: FTS5 tables cannot have primary key constraints, we keep chunk_id as plain column
        try:
            cursor.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id,
                    heading,
                    text
                );
            """)
        except sqlite3.OperationalError as e:
            # Fallback if FTS5 is not compiled (unlikely in python modern standard library)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chunks_fts (
                    chunk_id TEXT,
                    heading TEXT,
                    text TEXT
                );
            """)
            
        self.conn.commit()

    def add_chunks(self, chunks: list[ChunkRecord], embeddings: list[list[float]]):
        if len(chunks) != len(embeddings):
            raise ValueError("The number of chunks must match the number of embeddings.")
            
        cursor = self.conn.cursor()
        
        with self.conn:
            for chunk, emb in zip(chunks, embeddings):
                # Serialize vector float array to BLOB
                emb_bytes = np.array(emb, dtype=np.float32).tobytes()
                
                # Insert or replace in the standard chunks table
                cursor.execute("""
                    INSERT OR REPLACE INTO chunks (chunk_id, corpus, section_type, section_id, heading, text, embedding)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                """, (
                    chunk.chunk_id,
                    str(chunk.corpus),
                    str(chunk.section_type),
                    chunk.section_id,
                    chunk.heading,
                    chunk.text,
                    sqlite3.Binary(emb_bytes)
                ))
                
                # For FTS5 virtual table, delete first (to avoid duplicates since no primary key constraint) and insert
                cursor.execute("DELETE FROM chunks_fts WHERE chunk_id = ?;", (chunk.chunk_id,))
                cursor.execute("""
                    INSERT INTO chunks_fts (chunk_id, heading, text)
                    VALUES (?, ?, ?);
                """, (
                    chunk.chunk_id,
                    chunk.heading,
                    chunk.text
                ))

    def search_bm25(self, query: str, limit: int = 10) -> list[dict]:
        cursor = self.conn.cursor()
        
        # Split into lowercase words
        words = re.findall(r'\w+', query.lower())
        
        # Filter out common stop words
        stop_words = {
            "what", "is", "the", "of", "and", "a", "to", "in", "that", "it", "on", 
            "for", "with", "as", "was", "at", "by", "an", "be", "this", "are", 
            "which", "or", "how", "why", "where", "who", "whom", "does", "do", "did"
        }
        content_words = [w for w in words if w not in stop_words]
        
        if not content_words:
            # If all are stop words, fallback to all words
            content_words = words
            
        if not content_words:
            return []
            
        # Join words with OR operator for FTS5
        fts_query = " OR ".join(content_words)
        
        try:
            # SQLite FTS5 bm25() returns negative numbers. Lower is better.
            # We negate it so higher score is better for reciprocal rank fusion / downstream ranking.
            cursor.execute("""
                SELECT c.chunk_id, c.corpus, c.section_type, c.section_id, c.heading, c.text,
                       (-fts.score) as score
                FROM (
                    SELECT chunk_id, bm25(chunks_fts) as score
                    FROM chunks_fts
                    WHERE chunks_fts MATCH ?
                ) fts
                JOIN chunks c ON c.chunk_id = fts.chunk_id
                ORDER BY fts.score ASC
                LIMIT ?;
            """, (fts_query, limit))
            
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        except Exception as e:
            # Fallback if FTS MATCH fails or is not supported
            # Simple LIKE search fallback
            cursor.execute("""
                SELECT chunk_id, corpus, section_type, section_id, heading, text,
                       1.0 as score
                FROM chunks
                WHERE text LIKE ? OR heading LIKE ?
                LIMIT ?;
            """, (f"%{query}%", f"%{query}%", limit))
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def search_vector(self, query_vector: list[float], limit: int = 10) -> list[dict]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT chunk_id, corpus, section_type, section_id, heading, text, embedding FROM chunks;")
        rows = cursor.fetchall()
        
        if not rows:
            return []
            
        q_vec = np.array(query_vector, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        
        if q_norm == 0:
            return []
            
        results = []
        for row in rows:
            emb_bytes = row['embedding']
            if not emb_bytes:
                continue
                
            # Deserialization from BLOB
            db_vec = np.frombuffer(emb_bytes, dtype=np.float32)
            db_norm = np.linalg.norm(db_vec)
            
            if db_norm == 0:
                similarity = 0.0
            else:
                similarity = float(np.dot(q_vec, db_vec) / (q_norm * db_norm))
                
            results.append({
                "chunk_id": row["chunk_id"],
                "corpus": row["corpus"],
                "section_type": row["section_type"],
                "section_id": row["section_id"],
                "heading": row["heading"],
                "text": row["text"],
                "score": similarity
            })
            
        # Sort by similarity score descending
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:limit]

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[dict]:
        if not chunk_ids:
            return []
        cursor = self.conn.cursor()
        placeholders = ",".join(["?"] * len(chunk_ids))
        cursor.execute(f"""
            SELECT chunk_id, corpus, section_type, section_id, heading, text,
                   1.0 as score
            FROM chunks
            WHERE chunk_id IN ({placeholders});
        """, chunk_ids)
        rows = cursor.fetchall()
        return [dict(row) for row in rows]

    def clear(self):
        cursor = self.conn.cursor()
        with self.conn:
            cursor.execute("DELETE FROM chunks;")
            cursor.execute("DELETE FROM chunks_fts;")

    def close(self):
        self.conn.close()

import re
