"""
services/embedding_service.py
--------------------------------
Wrapper around sentence-transformers embeddings for local/dedicated hosts,
with automatic lightweight serverless fallback (Gemini Embeddings API + pure-Python
L2 feature-hashing) for Vercel deployment under the 250 MB bundle limit.
"""

import hashlib
import math
import os
import re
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


class _LightweightServerlessEmbeddings:
    """
    Zero-torch serverless embedder for Vercel / Lambda:
      1. Uses Google Gemini Embeddings REST API if GOOGLE_API_KEY is configured.
      2. Falls back cleanly to a deterministic 384-dim L2-normalized feature-hashing
         vector (word unigrams + character trigrams) with zero ML binary dependencies.
    """

    DIM = 384

    def _hash_embed(self, text: str) -> List[float]:
        vec = [0.0] * self.DIM
        cleaned = (text or "").lower().strip()
        tokens = re.findall(r"\b[a-z0-9]{2,}\b", cleaned)
        features = list(tokens)
        for tok in tokens:
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append(tok[i : i + 3])

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.DIM
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 1.5 if len(feat) > 3 else 0.75
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def _gemini_embed(self, text: str) -> List[float]:
        if not Config.GOOGLE_API_KEY or os.getenv("DISABLE_REMOTE_EMBEDDINGS") == "1":
            return []
        try:
            import httpx
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"text-embedding-004:embedContent?key={Config.GOOGLE_API_KEY}"
            )
            payload = {"content": {"parts": [{"text": text[:4000]}]}}
            with httpx.Client(timeout=4.0) as client:
                resp = client.post(url, json=payload)
                if resp.status_code == 200:
                    values = resp.json().get("embedding", {}).get("values")
                    if isinstance(values, list) and values:
                        norm = math.sqrt(sum(v * v for v in values)) or 1.0
                        return [float(v) / norm for v in values]
        except Exception:
            pass
        return []

    def embed_query(self, text: str) -> List[float]:
        remote = self._gemini_embed(text) if Config.IS_SERVERLESS else []
        return remote or self._hash_embed(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]


class _DirectSentenceTransformerWrapper:
    """Wrapper matching the LangChain embeddings interface using sentence-transformers directly."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        path_or_name = _find_local_model_path(model_name)
        try:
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
    """Lazily instantiate and cache the active embedding provider."""
    global _embeddings_instance
    if _embeddings_instance is not None:
        return _embeddings_instance

    if Config.IS_SERVERLESS or os.getenv("USE_LIGHTWEIGHT_EMBEDDINGS", "").lower() == "true":
        logger.info("Using Lightweight Serverless Embeddings (Vercel / zero-torch mode).")
        _embeddings_instance = _LightweightServerlessEmbeddings()
        return _embeddings_instance

    logger.info("Loading embedding model: %s", Config.EMBEDDING_MODEL)
    try:
        _embeddings_instance = _DirectSentenceTransformerWrapper(Config.EMBEDDING_MODEL)
    except Exception as e:
        logger.warning("Direct SentenceTransformer unavailable (%s); trying HuggingFaceEmbeddings.", e)
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            _embeddings_instance = HuggingFaceEmbeddings(
                model_name=Config.EMBEDDING_MODEL,
                model_kwargs={"local_files_only": True},
                encode_kwargs={"normalize_embeddings": True},
            )
        except Exception as e2:
            logger.warning("Falling back to Lightweight Serverless Embeddings (%s).", e2)
            _embeddings_instance = _LightweightServerlessEmbeddings()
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
