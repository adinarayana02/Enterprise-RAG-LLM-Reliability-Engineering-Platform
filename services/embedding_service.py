"""
services/embedding_service.py
--------------------------------
Wrapper around the sentence-transformers embedding model.
Supports both langchain-huggingface and direct sentence-transformers.
"""

import os
from typing import List

# Ensure offline loading from local cache to prevent network retry timeouts
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)

_embeddings_instance = None
_query_cache: dict = {}


def _find_local_model_path(model_name: str) -> str:
    """Find local snapshot path if already downloaded to bypass HF Hub name resolution completely."""
    safe_name = model_name.replace("/", "--")
    cache_base = os.path.expanduser(f"~/.cache/huggingface/hub/models--{safe_name}/snapshots")
    if os.path.exists(cache_base):
        try:
            snapshots = [s for s in os.listdir(cache_base) if os.path.isdir(os.path.join(cache_base, s))]
            if snapshots:
                return os.path.join(cache_base, snapshots[0])
        except Exception:
            pass
    return model_name


class _DirectSentenceTransformerWrapper:
    """Wrapper matching the LangChain embeddings interface using sentence-transformers directly."""
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        path_or_name = _find_local_model_path(model_name)
        try:
            # Prefer direct local directory if available for instant offline loading
            self.model = SentenceTransformer(path_or_name, local_files_only=True)
        except Exception:
            self.model = SentenceTransformer(path_or_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return [e.tolist() for e in embeddings]

    def embed_query(self, text: str) -> List[float]:
        embedding = self.model.encode([text], normalize_embeddings=True)[0]
        return embedding.tolist()


def get_embedding_function():
    """Lazily instantiate and cache the embedding model."""
    global _embeddings_instance
    if _embeddings_instance is None:
        logger.info("Loading embedding model: %s", Config.EMBEDDING_MODEL)
        try:
            _embeddings_instance = _DirectSentenceTransformerWrapper(Config.EMBEDDING_MODEL)
        except Exception as e:
            logger.warning("Direct SentenceTransformer failed, falling back to HuggingFaceEmbeddings: %s", e)
            from langchain_huggingface import HuggingFaceEmbeddings
            _embeddings_instance = HuggingFaceEmbeddings(
                model_name=Config.EMBEDDING_MODEL,
                model_kwargs={"local_files_only": True},
                encode_kwargs={"normalize_embeddings": True},
            )
    return _embeddings_instance


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a batch of texts into vectors."""
    embedder = get_embedding_function()
    return embedder.embed_documents(texts)


def embed_query(text: str) -> List[float]:
    """Embed a single query string into a vector with in-memory LRU caching."""
    clean = text.strip().lower()
    if clean in _query_cache:
        return _query_cache[clean]
    embedder = get_embedding_function()
    vec = embedder.embed_query(text)
    if len(_query_cache) < 2000:
        _query_cache[clean] = vec
    return vec
