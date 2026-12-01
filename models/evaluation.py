"""
models/evaluation.py
--------------------
Data classes and types for real-time RAG evaluation and quality grading.
Tracks context relevance, groundedness/faithfulness, citation accuracy,
latency, and standardized answer grades for production telemetry.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from datetime import datetime, timezone
import json


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class ClaimVerification:
    """Represents a single statement/claim extracted from an answer and verified against context."""
    claim_text: str
    is_grounded: bool
    supporting_chunk_id: Optional[str] = None
    supporting_chunk_snippet: Optional[str] = None
    confidence_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim_text": self.claim_text,
            "is_grounded": self.is_grounded,
            "supporting_chunk_id": self.supporting_chunk_id,
            "supporting_chunk_snippet": self.supporting_chunk_snippet,
            "confidence_score": round(self.confidence_score, 4),
        }


@dataclass
class CitationVerification:
    """Represents the verification of a specific [n] citation marker in the answer."""
    citation_index: int
    marker: str
    cited_chunk_id: Optional[str]
    document_name: Optional[str]
    is_valid: bool
    is_supporting: bool
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "citation_index": self.citation_index,
            "marker": self.marker,
            "cited_chunk_id": self.cited_chunk_id,
            "document_name": self.document_name,
            "is_valid": self.is_valid,
            "is_supporting": self.is_supporting,
            "reason": self.reason,
        }


@dataclass
class EvaluationResult:
    """
    Complete evaluation payload for a single production query turn.
    Stored in memory, reported to the client UI, and written to results.csv.
    """
    request_id: str
    timestamp: str = field(default_factory=_utcnow_iso)
    question: str = ""
    answer: str = ""
    context_relevance_score: float = 0.0    # 0.0 to 1.0
    faithfulness_score: float = 0.0          # 0.0 to 1.0 (groundedness)
    citation_accuracy: float = 0.0           # 0.0 to 1.0
    citations_verified_count: int = 0
    citations_total_count: int = 0
    answer_grade: str = "CORRECT_AND_CITED"  # CORRECT_AND_CITED | CORRECT_REFUSAL | INCORRECT_REFUSAL | INCORRECT
    first_token_ms: float = 0.0
    total_ms: float = 0.0
    retries: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    retrieval_setting: str = "Balanced"      # Baseline | Balanced | Advanced
    provider: str = "Gemini"
    status: str = "SUCCESS"                  # SUCCESS | RATE_LIMITED | CIRCUIT_OPEN | TIMEOUT | ERROR
    error_message: Optional[str] = None
    claims_analysis: List[ClaimVerification] = field(default_factory=list)
    citations_analysis: List[CitationVerification] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            "question": self.question,
            "answer": self.answer,
            "context_relevance_score": round(self.context_relevance_score, 4),
            "faithfulness_score": round(self.faithfulness_score, 4),
            "citation_accuracy": round(self.citation_accuracy, 4),
            "citations_verified_count": self.citations_verified_count,
            "citations_total_count": self.citations_total_count,
            "answer_grade": self.answer_grade,
            "first_token_ms": round(self.first_token_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "retries": self.retries,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "retrieval_setting": self.retrieval_setting,
            "provider": self.provider,
            "status": self.status,
            "error_message": self.error_message,
            "claims_analysis": [c.to_dict() for c in self.claims_analysis],
            "citations_analysis": [c.to_dict() for c in self.citations_analysis],
        }

    def to_csv_row(self, scenario: str = "Production", source: str = "user_chat") -> Dict[str, Any]:
        """
        Formats row matching the exact results.csv schema defined in README:
        request_id,scenario,source,start_time,first_token_ms,total_ms,status,retries,tokens_in,tokens_out,retrieval_setting,answer_grade
        """
        return {
            "request_id": self.request_id,
            "scenario": scenario,
            "source": source,
            "start_time": self.timestamp,
            "first_token_ms": round(self.first_token_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "status": self.status,
            "retries": self.retries,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "retrieval_setting": self.retrieval_setting,
            "answer_grade": self.answer_grade,
        }
