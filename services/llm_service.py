"""
services/llm_service.py
-----------------------
LLM abstraction wrapper maintaining backward compatibility.
Delegates to the active LLM provider (Google Gemini, Stand-in Provider, or Hugging Face).
"""

from typing import List, Dict, Any, Optional

from services.llm_provider import (
    get_active_provider,
    set_active_provider,
    SYSTEM_PROMPT,
    USER_TEMPLATE,
)
from utils.logger import get_logger

logger = get_logger(__name__)


def build_context_block(retrieved_chunks: List[dict]) -> str:
    """Builds numbered context block for LLM prompt."""
    parts = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        parts.append(f"[{i}] {chunk['text']}")
    return "\n\n".join(parts)


def generate_answer(
    question: str,
    history: str,
    context: str,
    citation_list: str,
) -> Dict[str, Any]:
    """Generates grounded answer from the active provider."""
    provider = get_active_provider()
    return provider.generate_answer(
        question=question,
        history=history,
        context=context,
        citation_list=citation_list,
    )


def generate_document_summary(document_text: str) -> str:
    """Generates concise summary of document text."""
    provider = get_active_provider()
    return provider.generate_summary(document_text)


def generate_suggested_questions(document_text: str, n: int = 3) -> List[str]:
    """Generates suggested questions from document text."""
    provider = get_active_provider()
    return provider.generate_suggested_questions(document_text, n=n)


def get_llm():
    """Returns underlying LLM client if available."""
    provider = get_active_provider()
    if hasattr(provider, "_client"):
        return provider._client
    return provider
