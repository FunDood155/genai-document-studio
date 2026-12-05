"""Local Chroma index with a recoverable SQLite document manifest."""
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from threading import RLock

import chromadb
from chromadb.config import Settings
from filelock import FileLock, Timeout

from services.chunking import MAX_PASSAGE_CHARACTERS, OVERLAP, TARGET, chunk_document
from services.document_loader import DocumentError, load_document
from services.embeddings import DIMENSION, MODEL, validate_vectors

MAX_DOCUMENTS = 20
MAX_LIBRARY_CHUNKS = 5_000
COLLECTION = "document_studio"


class LibraryError(RuntimeError):
    pass


class DuplicateDocument(LibraryError):
    pass


class UnknownDocument(LibraryError):
    pass


class Library:
    def __init__(self, path, embeddings, *, target=TARGET, overlap=OVERLAP):
        self.path = Path(path).resolve()
        self.path.mkdir(parents=True, exist_ok=True)
        self.embeddings = embeddings
        self.target = target
        self.overlap = overlap
        self.mutex = RLock()
        self.lock = FileLock(self.path / ".library.lock", timeout=0, thread_local=False)
        self.db = None
        try:
            self.lock.acquire()
        except Timeout as error:
            raise LibraryError("This library is already open in another process. Close it and retry.") from error

        config = {
            "schema": 1, "embedding": f"Chroma ONNX {MODEL}", "dimensions": DIMENSION,
            "target_tokens": target, "overlap_tokens": overlap, "distance": "cosine",
            "max_passage_characters": MAX_PASSAGE_CHARACTERS,
        }
        incompatible = "The index configuration differs. Use a new data directory and re-upload documents from their originals."
        try:
            self.client = chromadb.PersistentClient(
                path=str(self.path / "vector_db"), settings=Settings(anonymized_telemetry=False),
            )
            self.collection = self.client.get_or_create_collection(
                COLLECTION, metadata=config, configuration={"hnsw": {"space": "cosine"}},
                embedding_function=None,
            )
            if self.collection.metadata != config or self.collection.configuration["hnsw"]["space"] != "cosine":
                raise LibraryError(incompatible)

            self.db = sqlite3.connect(self.path / "manifest.sqlite3", check_same_thread=False, isolation_level=None)
            self.db.row_factory = sqlite3.Row
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, pages INTEGER,
                    skipped_pages TEXT NOT NULL, chunks INTEGER NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('indexing', 'indexed', 'deleting'))
                )
            """)
            for row in self.db.execute("SELECT id FROM documents WHERE status != 'indexed'").fetchall():
                self._remove(row["id"])
            expected = self.db.execute("SELECT COALESCE(SUM(chunks), 0) FROM documents").fetchone()[0]
            if self.collection.count() != expected:
                raise LibraryError("The manifest and index differ. Preserve this data directory and re-index in a new one.")
        except Exception:
            self.close()
            raise

    def close(self):
        with self.mutex:
            if self.db is not None:
                self.db.close()
                self.db = None
            self.lock.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @staticmethod
    def _document(row):
        document = dict(row)
        document["skipped_pages"] = json.loads(document["skipped_pages"])
        return document

    def documents(self):
        with self.mutex:
            rows = self.db.execute("SELECT * FROM documents WHERE status = 'indexed' ORDER BY rowid DESC")
            return [self._document(row) for row in rows]

    def _remove(self, doc_id):
        self.collection.delete(where={"document_id": doc_id})
        self.db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    def add(self, filename, data):
        doc_id = sha256(data).hexdigest()
        with self.mutex:
            existing = self.db.execute("SELECT status FROM documents WHERE id = ?", (doc_id,)).fetchone()
            if existing and existing["status"] == "indexed":
                raise DuplicateDocument("An identical file is already indexed.")
            if existing:
                self._remove(doc_id)
            total, chunks_used = self.db.execute(
                "SELECT COUNT(*), COALESCE(SUM(chunks), 0) FROM documents"
            ).fetchone()
            if total >= MAX_DOCUMENTS:
                raise DocumentError("The library already contains 20 documents.")
            document = load_document(filename, data)
            chunks = chunk_document(document, self.embeddings.tokenizer, self.target, self.overlap)
            if chunks_used + len(chunks) > MAX_LIBRARY_CHUNKS:
                raise DocumentError("Indexing this file would exceed the library's 5,000-chunk limit.")
            self.db.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, 'indexing')",
                (doc_id, document.name, document.pages, json.dumps(document.skipped_pages), len(chunks)),
            )
            try:
                for offset in range(0, len(chunks), 32):
                    batch = chunks[offset:offset + 32]
                    passages = [chunk.text for chunk in batch]
                    vectors = validate_vectors(self.embeddings.embed(passages), len(batch))
                    metadata = []
                    for chunk in batch:
                        source = {"document_id": doc_id, "filename": document.name, "chunk": chunk.index}
                        if chunk.page is not None:
                            source["page"] = chunk.page
                        else:
                            source.update(line_start=chunk.line_start, line_end=chunk.line_end)
                        metadata.append(source)
                    self.collection.add(
                        ids=[f"{doc_id}:{chunk.index}" for chunk in batch],
                        documents=passages, metadatas=metadata, embeddings=vectors,
                    )
                self.db.execute("UPDATE documents SET status = 'indexed' WHERE id = ?", (doc_id,))
            except Exception:
                try:
                    self._remove(doc_id)
                except Exception as error:
                    raise LibraryError("Indexing stopped. Restart the app to recover the incomplete upload.") from error
                raise
            row = self.db.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return self._document(row)

    def delete(self, doc_id):
        with self.mutex:
            row = self.db.execute("SELECT status FROM documents WHERE id = ?", (doc_id,)).fetchone()
            if not row or row["status"] == "indexing":
                raise UnknownDocument("The selected document is not indexed.")
            self.db.execute("UPDATE documents SET status = 'deleting' WHERE id = ?", (doc_id,))
            try:
                self._remove(doc_id)
            except Exception as error:
                raise LibraryError("Deletion paused. Retry deletion or restart to recover it.") from error

    def search(self, question, top_k, document_ids, cutoff):
        with self.mutex:
            available = {row["id"]: row["chunks"] for row in self.db.execute(
                "SELECT id, chunks FROM documents WHERE status = 'indexed'"
            )}
            if document_ids and any(doc_id not in available for doc_id in document_ids):
                raise UnknownDocument("A selected document is no longer indexed.")
            allowed = document_ids or list(available)
            if not allowed:
                return []
            vectors = validate_vectors(self.embeddings.embed([question]), 1)
            result = self.collection.query(
                query_embeddings=vectors, where={"document_id": {"$in": allowed}},
                n_results=min(sum(available[doc_id] for doc_id in allowed), top_k * 2),
                include=["documents", "metadatas", "distances"],
            )
            matches, seen = [], set()
            for chunk_id, text, source, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            ):
                similarity = max(-1.0, min(1.0, 1.0 - distance))
                if similarity < cutoff or (source["document_id"], text) in seen:
                    continue
                seen.add((source["document_id"], text))
                matches.append({"id": chunk_id, "text": text, "similarity": similarity, **source})
                if len(matches) == top_k:
                    break
            return matches
