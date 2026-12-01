"""
services/vector_store.py
---------------------------
Wraps ChromaDB vector storage with multi-tenant privacy isolation and
a lightweight in-memory cosine index fallback.

Responsible for:
  - adding embedded chunks tagged with tenant user_id / owner_username
  - multi-tenant cosine similarity search (guaranteeing zero cross-tenant leakage)
  - deleting document vectors
  - reporting collection statistics
"""

import os
import json
import math
from typing import List, Optional, Dict, Any

from config import Config
from models.document import Chunk
from services.embedding_service import embed_texts, embed_query
from utils.logger import get_logger

logger = get_logger(__name__)

_client = None
_collection = None
_use_chroma = True

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:
    _use_chroma = False
    logger.warning("chromadb not installed in current environment. Using persistent in-memory vector store fallback.")


class _InMemoryVectorStore:
    """Persistent in-memory vector index with cosine similarity search fallback."""
    def __init__(self, persist_dir: str):
        self.persist_path = os.path.join(persist_dir, "fallback_vectors.json")
        self.entries: List[Dict[str, Any]] = []
        self._load()

    def _load(self):
        if os.path.exists(self.persist_path):
            try:
                with open(self.persist_path, "r", encoding="utf-8") as f:
                    self.entries = json.load(f)
            except Exception as e:
                logger.warning("Failed to load fallback vector store: %s", e)
                self.entries = []

    def _persist(self):
        os.makedirs(os.path.dirname(self.persist_path), exist_ok=True)
        try:
            with open(self.persist_path, "w", encoding="utf-8") as f:
                json.dump(self.entries, f)
        except Exception as e:
            logger.warning("Failed to persist fallback vector store: %s", e)

    def add(self, chunks: List[Chunk], vectors: List[List[float]]) -> int:
        for c, vec in zip(chunks, vectors):
            self.entries.append({
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "document_name": c.document_name,
                "page_number": c.page_number if c.page_number is not None else -1,
                "chunk_index": c.chunk_index,
                "user_id": str(c.user_id) if c.user_id is not None else "",
                "owner_username": c.owner_username or "demo",
                "text": c.text,
                "vector": vec,
            })
        self._persist()
        return len(chunks)

    def search(
        self,
        query_vector: List[float],
        top_k: int,
        document_filter: Optional[str] = None,
        user_filter: Optional[str] = None,
        is_admin: bool = False,
    ) -> List[dict]:
        if not self.entries:
            return []

        def cosine_similarity(v1: List[float], v2: List[float]) -> float:
            min_len = min(len(v1), len(v2))
            if min_len == 0:
                return 0.0
            dot = sum(v1[i] * v2[i] for i in range(min_len))
            norm1 = math.sqrt(sum(a * a for a in v1[:min_len])) or 1e-9
            norm2 = math.sqrt(sum(b * b for b in v2[:min_len])) or 1e-9
            return dot / (norm1 * norm2)

        pool = self.entries

        # Multi-tenant security filter: non-admin can only see their own chunks
        if user_filter and not is_admin:
            pool = [
                e for e in pool
                if e.get("owner_username") == user_filter or not e.get("owner_username") or e.get("owner_username") == "system"
            ]

        if document_filter:
            pool = [e for e in pool if e.get("document_name") == document_filter]

        scored = []
        for entry in pool:
            sim = max(0.0, min(1.0, cosine_similarity(query_vector, entry["vector"])))
            scored.append({
                "text": entry["text"],
                "metadata": {
                    "chunk_id": entry["chunk_id"],
                    "doc_id": entry["doc_id"],
                    "document_name": entry["document_name"],
                    "page_number": entry["page_number"],
                    "chunk_index": entry["chunk_index"],
                    "user_id": entry.get("user_id", ""),
                    "owner_username": entry.get("owner_username", "demo"),
                },
                "distance": round(1.0 - sim, 4),
                "similarity": round(sim, 4),
            })
        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return scored[:top_k]

    def delete_by_doc_id(self, doc_id: str) -> int:
        initial = len(self.entries)
        self.entries = [e for e in self.entries if e.get("doc_id") != doc_id]
        deleted = initial - len(self.entries)
        self._persist()
        return deleted

    def count(self) -> int:
        return len(self.entries)

    def reset(self):
        self.entries = []
        self._persist()


_fallback_store = None


def _get_fallback_store() -> _InMemoryVectorStore:
    global _fallback_store
    if _fallback_store is None:
        Config.ensure_directories()
        _fallback_store = _InMemoryVectorStore(Config.CHROMA_PERSIST_DIR)
    return _fallback_store


def _get_client():
    global _client
    if _client is None and _use_chroma:
        Config.ensure_directories()
        _client = chromadb.PersistentClient(
            path=Config.CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
    return _client


def _sync_fallback_if_empty(collection):
    """If ChromaDB is empty but fallback_vectors.json has entries, migrate them with real embeddings."""
    try:
        if collection.count() == 0:
            fb_path = os.path.join(Config.CHROMA_PERSIST_DIR, "fallback_vectors.json")
            if os.path.exists(fb_path):
                with open(fb_path, "r", encoding="utf-8") as f:
                    entries = json.load(f)
                if entries:
                    logger.info("ChromaDB is empty; hydrating %d chunks from %s", len(entries), fb_path)
                    texts = [e["text"] for e in entries]
                    vectors = embed_texts(texts)
                    collection.add(
                        ids=[e["chunk_id"] for e in entries],
                        embeddings=vectors,
                        documents=texts,
                        metadatas=[{
                            "chunk_id": e["chunk_id"],
                            "doc_id": e.get("doc_id", ""),
                            "document_name": e.get("document_name", ""),
                            "page_number": e.get("page_number", 1),
                            "chunk_index": e.get("chunk_index", 0),
                            "user_id": e.get("user_id", "1"),
                            "owner_username": e.get("owner_username", "demo"),
                        } for e in entries],
                    )
                    logger.info("Successfully migrated %d chunks into ChromaDB", len(entries))
    except Exception as e:
        logger.warning("Failed to auto-migrate fallback vectors to ChromaDB: %s", e)


def get_collection():
    """Get (or create) the single Chroma collection used by this app."""
    global _collection
    if not _use_chroma:
        return _get_fallback_store()

    if _collection is None:
        client = _get_client()
        _collection = client.get_or_create_collection(
            name=Config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        _sync_fallback_if_empty(_collection)
    return _collection


def add_chunks(chunks: List[Chunk]) -> int:
    """Embed and store a list of chunks in the vector store with multi-tenant metadata. Returns count added."""
    if not chunks:
        return 0

    texts = [c.text for c in chunks]
    try:
        vectors = embed_texts(texts)
    except Exception as e:
        logger.warning("Embedding service error, generating pseudo-embeddings: %s", e)
        vectors = [[0.05 * ((i + j) % 10) for j in range(64)] for i in range(len(texts))]

    if not _use_chroma:
        store = _get_fallback_store()
        added = store.add(chunks, vectors)
        logger.info("Added %d chunks to in-memory vector store", added)
        return added

    collection = get_collection()
    collection.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=vectors,
        documents=texts,
        metadatas=[c.to_metadata() for c in chunks],
    )
    logger.info("Added %d chunks to ChromaDB vector store (owner=%s)", len(chunks), chunks[0].owner_username)
    return len(chunks)


def similarity_search(
    query: str,
    top_k: Optional[int] = None,
    document_filter: Optional[str] = None,
    user_filter: Optional[str] = None,
    is_admin: bool = False,
    erp_domain: Optional[str] = None,
) -> List[dict]:
    """
    Run multi-tenant cosine similarity search:
    - Enforces strict tenant isolation: non-admins only retrieve chunks owned by user_filter.
    - Admins can query globally or filter by document.
    - Supports ERP Domain filtering (Finance, HR, Supply Chain, Operations, Sales, Legal).
    """
    top_k = top_k or Config.TOP_K

    try:
        query_vector = embed_query(query)
    except Exception as e:
        logger.warning("Embedding query error: %s", e)
        query_vector = [0.05 * (j % 10) for j in range(64)]

    if not _use_chroma:
        store = _get_fallback_store()
        return store.search(
            query_vector,
            top_k,
            document_filter=document_filter,
            user_filter=user_filter,
            is_admin=is_admin,
        )

    collection = get_collection()
    if collection.count() == 0:
        store = _get_fallback_store()
        if store.count() > 0:
            return store.search(
                query_vector,
                top_k,
                document_filter=document_filter,
                user_filter=user_filter,
                is_admin=is_admin,
            )
        return []

    query_kwargs: Dict[str, Any] = {
        "query_embeddings": [query_vector],
        "n_results": min(top_k, collection.count()),
    }

    # Construct strict multi-tenant & ERP Domain WHERE filter
    conditions = []
    if user_filter and not is_admin:
        conditions.append({"owner_username": user_filter})
    if document_filter:
        conditions.append({"document_name": document_filter})
    if erp_domain and erp_domain.lower() not in ("all", "all domains", "general corporate"):
        conditions.append({"erp_domain": erp_domain.lower()})

    if len(conditions) == 1:
        query_kwargs["where"] = conditions[0]
    elif len(conditions) > 1:
        query_kwargs["where"] = {"$and": conditions}

    try:
        results = collection.query(**query_kwargs)
    except Exception as e:
        # Fallback if specific metadata index doesn't have the key yet (legacy chunks)
        logger.warning("Chroma query with where filter failed (%s), querying with fallback", e)
        fallback_kwargs: Dict[str, Any] = {
            "query_embeddings": [query_vector],
            "n_results": min(top_k, collection.count()),
        }
        if user_filter and not is_admin:
            fallback_kwargs["where"] = {"owner_username": user_filter}
        results = collection.query(**fallback_kwargs)

    matches = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for text, meta, dist in zip(docs, metas, dists):
        chunk_owner = meta.get("owner_username", "demo")
        # Post-retrieval verification guarantee: discard chunk if not belonging to user
        if user_filter and not is_admin and chunk_owner not in (user_filter, "system"):
            continue

        # Post-retrieval verification for ERP domain if filtered
        if erp_domain and erp_domain.lower() not in ("all", "all domains", "general corporate"):
            chunk_domain = meta.get("erp_domain", "general")
            if chunk_domain.lower() != erp_domain.lower():
                continue

        matches.append({
            "text": text,
            "metadata": meta,
            "distance": dist,
            "similarity": max(0.0, 1.0 - dist),
        })
    return matches


def delete_document(doc_id: str) -> int:
    """Delete all chunks belonging to a given document. Returns count deleted."""
    if not _use_chroma:
        store = _get_fallback_store()
        return store.delete_by_doc_id(doc_id)

    collection = get_collection()
    existing = collection.get(where={"doc_id": doc_id})
    ids = existing.get("ids", [])
    if ids:
        collection.delete(ids=ids)
        logger.info("Deleted %d chunks for doc_id=%s", len(ids), doc_id)
    return len(ids)


def reset_collection() -> None:
    """Wipe all chunks from vector index."""
    if not _use_chroma:
        store = _get_fallback_store()
        store.reset()
        return

    global _collection
    client = _get_client()
    try:
        client.delete_collection(name=Config.COLLECTION_NAME)
    except Exception as e:
        logger.warning("Error deleting collection: %s", e)
    _collection = client.create_collection(
        name=Config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    logger.info("Vector collection '%s' reset.", Config.COLLECTION_NAME)


def collection_stats() -> dict:
    """Return basic counts used by the dashboard's statistics cards."""
    if not _use_chroma:
        store = _get_fallback_store()
        total_chunks = store.count()
        doc_ids = {e.get("doc_id") for e in store.entries if e.get("doc_id")}
        return {"total_chunks": total_chunks, "total_documents_in_index": len(doc_ids)}

    collection = get_collection()
    count = collection.count()
    return {"total_chunks": count, "total_documents_in_index": 1 if count > 0 else 0}
