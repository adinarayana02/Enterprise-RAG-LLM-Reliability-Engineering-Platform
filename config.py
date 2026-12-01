"""
config.py
---------
Centralized application configuration for The Relay:
Enterprise RAG & LLM Reliability Engineering Platform.

Loads all secrets and tunables from .env or environment variables so that no credentials
or environment-specific values are ever hard-coded in the source tree.
"""

import os
from typing import Dict, Any

# Load variables from .env into the process environment as early as possible.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # Graceful standard library fallback if python-dotenv is not installed yet
    _env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(_env_file):
        try:
            with open(_env_file, "r", encoding="utf-8") as _f:
                for _line in _f:
                    _line = _line.strip()
                    if _line and not _line.startswith("#") and "=" in _line:
                        _k, _v = _line.split("=", 1)
                        os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))
        except Exception:
            pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IS_SERVERLESS = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"))
RUNTIME_BASE = "/tmp/the_relay" if IS_SERVERLESS else BASE_DIR


class Config:
    """Application-wide configuration values."""

    BASE_DIR: str = BASE_DIR
    IS_SERVERLESS: bool = IS_SERVERLESS
    STATIC_DIR: str = os.path.join(BASE_DIR, "static")
    TEMPLATES_DIR: str = os.path.join(BASE_DIR, "templates")

    # --- App / Session ---
    SECRET_KEY: str = os.getenv("SECRET_KEY", "relay-dev-secret-key-2026")
    DEBUG: bool = False if IS_SERVERLESS else (os.getenv("FLASK_DEBUG", "True").lower() == "true")
    MAX_CONTENT_LENGTH: int = int(os.getenv("MAX_CONTENT_LENGTH_MB", "25")) * 1024 * 1024

    # --- LLM Providers & Keys ---
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    HF_API_KEY: str = os.getenv("HF_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    HF_MODEL: str = os.getenv("HF_MODEL", "Qwen/Qwen2.5-Coder-32B-Instruct")

    # LLM Provider selection: "gemini" | "standin" | "huggingface"
    # Defaults to gemini if key is present, otherwise standin (so the app works out of the box!)
    LLM_PROVIDER: str = os.getenv(
        "LLM_PROVIDER",
        "gemini" if os.getenv("GOOGLE_API_KEY") else ("huggingface" if os.getenv("HF_API_KEY") else "standin")
    )

    # --- Stand-in Provider Simulation Tunables ---
    STANDIN_BASE_LATENCY_MS: float = float(os.getenv("STANDIN_BASE_LATENCY_MS", "100"))
    STANDIN_FAILURE_RATE: float = float(os.getenv("STANDIN_FAILURE_RATE", "0.0"))
    STANDIN_SIMULATE_RATE_LIMIT: bool = os.getenv("STANDIN_SIMULATE_RATE_LIMIT", "False").lower() == "true"

    # --- Embeddings ---
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # --- Storage & Persistence ---
    DATABASE_DIR: str = os.path.join(RUNTIME_BASE, "database")
    UPLOAD_FOLDER: str = os.path.join(RUNTIME_BASE, os.getenv("UPLOAD_FOLDER", "documents/uploaded_files"))
    CHROMA_PERSIST_DIR: str = os.path.join(RUNTIME_BASE, os.getenv("CHROMA_PERSIST_DIR", "database/chroma_db"))
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "enterprise_rag_docs")
    RESULTS_CSV_PATH: str = os.path.join(RUNTIME_BASE, os.getenv("RESULTS_CSV_PATH", "results.csv"))

    # --- RAG Retrieval Presets (per README specification) ---
    RETRIEVAL_CONFIGS: Dict[str, Dict[str, Any]] = {
        "baseline": {
            "name": "Baseline",
            "chunk_size": 500,
            "top_k": 3,
            "rerank": False,
            "description": "500 chars, Top-3 chunks, standard semantic retrieval",
        },
        "balanced": {
            "name": "Balanced",
            "chunk_size": 800,
            "top_k": 5,
            "rerank": True,
            "description": "800 chars, Top-5 chunks, hybrid semantic + keyword reranking",
        },
        "advanced": {
            "name": "Advanced",
            "chunk_size": 1200,
            "top_k": 8,
            "rerank": True,
            "description": "1200 chars, Top-8 chunks, deep hybrid retrieval & fusion",
        },
    }
    ACTIVE_RETRIEVAL_CONFIG: str = os.getenv("ACTIVE_RETRIEVAL_CONFIG", "balanced")

    # Default tunings
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "800"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    TOP_K: int = int(os.getenv("TOP_K", "5"))

    # --- LLM Reliability Layer Tunables ---
    MAX_RPM: int = int(os.getenv("MAX_RPM", "60"))
    MAX_TPM: int = int(os.getenv("MAX_TPM", "60000"))
    DAILY_TOKEN_BUDGET: int = int(os.getenv("DAILY_TOKEN_BUDGET", "1000000"))
    MAX_CONCURRENT_REQUESTS: int = int(os.getenv("MAX_CONCURRENT_REQUESTS", "5"))
    MAX_QUEUE_SIZE: int = int(os.getenv("MAX_QUEUE_SIZE", "50"))
    REQUEST_TIMEOUT_SECONDS: float = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "25.0"))
    
    # Circuit Breaker
    CIRCUIT_BREAKER_FAILURE_THRESHOLD: int = int(os.getenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "5"))
    CIRCUIT_BREAKER_RECOVERY_TIMEOUT: float = float(os.getenv("CIRCUIT_BREAKER_RECOVERY_TIMEOUT", "30.0"))
    
    # Retry & Exponential Backoff
    MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "3"))
    INITIAL_BACKOFF: float = float(os.getenv("INITIAL_BACKOFF", "0.5"))
    BACKOFF_FACTOR: float = float(os.getenv("BACKOFF_FACTOR", "2.0"))
    MAX_BACKOFF: float = float(os.getenv("MAX_BACKOFF", "8.0"))

    # --- Uploads ---
    ALLOWED_EXTENSIONS = {"pdf", "txt", "md", "markdown", "docx", "csv", "xlsx"}

    @staticmethod
    def ensure_directories() -> None:
        """Create required runtime directories and data files if missing."""
        os.makedirs(Config.DATABASE_DIR, exist_ok=True)
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(Config.CHROMA_PERSIST_DIR, exist_ok=True)
        # Ensure results.csv exists with proper header if not already present
        if not os.path.exists(Config.RESULTS_CSV_PATH):
            header = "request_id,scenario,source,start_time,first_token_ms,total_ms,status,retries,tokens_in,tokens_out,retrieval_setting,answer_grade\n"
            try:
                with open(Config.RESULTS_CSV_PATH, "w", encoding="utf-8") as f:
                    f.write(header)
            except Exception:
                pass


def validate_config() -> list:
    """
    Validate critical configuration at startup.
    Returns warnings list. If neither Gemini nor HF key is present,
    we inform the user that Stand-in Provider is active for simulation & benchmarking.
    """
    warnings = []
    if not Config.GOOGLE_API_KEY and not Config.HF_API_KEY:
        warnings.append(
            "Neither GOOGLE_API_KEY nor HF_API_KEY is configured in .env. "
            "Stand-in Provider is active (simulating responses, latency, and quota handling for testing)."
        )
    elif Config.LLM_PROVIDER == "gemini" and not Config.GOOGLE_API_KEY:
        warnings.append(
            "GOOGLE_API_KEY is not set. Add your Gemini API key to the .env file "
            "or switch to Stand-in Provider in Reliability settings."
        )
    return warnings
