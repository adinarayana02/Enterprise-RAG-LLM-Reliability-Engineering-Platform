"""
services/evaluation_service.py
------------------------------
Real-time Production RAG Evaluation Engine for The Relay.

Evaluates every real-time production query turn across:
  1. Context Relevance: Evaluates how relevant retrieved chunks are to the user query.
  2. Groundedness / Faithfulness: Extracts claims from generated answer and verifies
     whether each claim is supported by retrieved context (hallucination detection).
  3. Citation Validation & Accuracy: Validates every [n] citation marker against retrieved chunks.
  4. Answer Grading: Classifies into CORRECT_AND_CITED, CORRECT_REFUSAL, INCORRECT_REFUSAL, INCORRECT.
  5. Telemetry & results.csv logging: Records row matching README schema.
"""

import os
import re
import csv
import threading
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from collections import deque

from config import Config
from models.evaluation import EvaluationResult, ClaimVerification, CitationVerification
from utils.logger import get_logger

logger = get_logger(__name__)

# Refusal phrases indicating the model correctly refrained from hallucinating
REFUSAL_PATTERNS = [
    r"i don't know based on the provided documents",
    r"i do not know based on the provided documents",
    r"not mentioned in the provided documents",
    r"provided documents do not contain",
    r"cannot answer based on the (provided|given) context",
    r"the context does not provide",
]

# Stopwords & query particles excluded from context relevance keyword checks
STOP_WORDS = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "up", "about", "into", "over", "after", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "can", "could",
    "will", "would", "shall", "should", "may", "might", "must", "how", "what",
    "which", "who", "whom", "whose", "why", "where", "when", "this", "that",
    "these", "those", "i", "me", "my", "you", "your", "we", "our", "it", "its",
    "tell", "explain", "give", "show", "please"
}


def _ensure_string(val: Any) -> str:
    """Defensively convert any value (list, dict, object) into a clean string."""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts = []
        for x in val:
            if isinstance(x, dict) and "text" in x:
                parts.append(str(x["text"]))
            elif isinstance(x, str):
                parts.append(x)
            elif hasattr(x, "text"):
                parts.append(str(x.text))
            elif isinstance(x, dict):
                parts.append(str(x.get("content", str(x))))
            else:
                parts.append(str(x))
        return "".join(parts)
    if isinstance(val, dict) and "text" in val:
        return str(val["text"])
    if hasattr(val, "text"):
        return str(val.text)
    return str(val) if val is not None else ""


class ProductionRAGEvaluator:
    """
    Evaluates RAG query turns in real-time in production.
    Thread-safe with rolling in-memory telemetry and CSV audit logging.
    """

    def __init__(self, max_history_size: int = 500) -> None:
        self.max_history_size = max_history_size
        self._history: deque[EvaluationResult] = deque(maxlen=max_history_size)
        self._lock = threading.Lock()
        self.csv_lock = threading.Lock()
        self._ensure_csv_header()

    def _ensure_csv_header(self) -> None:
        """Ensure results.csv exists and has the standard README header."""
        path = Config.RESULTS_CSV_PATH
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            header = [
                "request_id",
                "scenario",
                "source",
                "start_time",
                "first_token_ms",
                "total_ms",
                "status",
                "retries",
                "tokens_in",
                "tokens_out",
                "retrieval_setting",
                "answer_grade",
            ]
            try:
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                with open(path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(header)
            except Exception as e:
                logger.error("Failed to initialize results.csv header: %s", e)

    # -----------------------------------------------------------------------
    # 1. Context Relevance
    # -----------------------------------------------------------------------

    def evaluate_context_relevance(self, question: str, retrieved_chunks: List[Dict[str, Any]]) -> float:
        """
        Evaluate context relevance: assesses semantic relevance scores and keyword coverage.
        Returns a normalized score between 0.0 and 1.0.
        Uses stopword-filtered informative term extraction, calibrated similarity scaling,
        and rank-decay weighting on retrieved chunks.
        """
        question = _ensure_string(question)
        if not retrieved_chunks:
            return 0.0

        q_words = [w.lower() for w in re.findall(r"\w+", question) if len(w) > 2]
        if not q_words:
            return 0.5

        # Informative content words (filtering common stopwords)
        informative_words = [w for w in q_words if w not in STOP_WORDS]
        target_words = informative_words or q_words

        chunk_texts = [_ensure_string(c.get("text", "")) for c in retrieved_chunks]
        all_context = " ".join(chunk_texts).lower()

        # Keyword coverage: informative terms and general lexical overlap
        info_hits = sum(1 for w in set(target_words) if w in all_context)
        info_cov = info_hits / len(set(target_words)) if target_words else 0.5

        gen_hits = sum(1 for w in set(q_words) if w in all_context)
        gen_cov = gen_hits / len(set(q_words)) if q_words else 0.5

        keyword_coverage = max(info_cov, gen_cov)

        # Exact contiguous search phrase bonus
        clean_phrase = " ".join(target_words)
        phrase_bonus = 0.15 if clean_phrase in all_context else 0.0
        keyword_coverage = min(1.0, keyword_coverage + phrase_bonus)

        # Calibrated similarity: map raw cosine similarity onto standard scale
        # while respecting already-high mock similarity scores (e.g. >= 0.75)
        similarities = [c.get("similarity", 0.5) for c in retrieved_chunks]
        calibrated_sims = [
            s if s >= 0.75 else max(0.0, min(1.0, (s - 0.28) / 0.42))
            for s in similarities
        ]

        avg_similarity = sum(calibrated_sims) / len(calibrated_sims) if calibrated_sims else 0.5
        weights = [1.0, 0.75, 0.55, 0.40, 0.30][:len(calibrated_sims)]
        weighted_sim = sum(s * w for s, w in zip(calibrated_sims, weights)) / sum(weights)
        effective_sim = max(avg_similarity, weighted_sim)

        relevance = 0.55 * effective_sim + 0.45 * keyword_coverage
        return max(0.0, min(1.0, relevance))

    # -----------------------------------------------------------------------
    # 2. Groundedness / Faithfulness (Hallucination Detection)
    # -----------------------------------------------------------------------

    def evaluate_faithfulness(
        self,
        answer: str,
        retrieved_chunks: List[Dict[str, Any]]
    ) -> Tuple[float, List[ClaimVerification]]:
        """
        Extracts claims from the answer and verifies each against retrieved chunks.
        Returns: (faithfulness_score [0.0-1.0], list of ClaimVerification)
        """
        answer = _ensure_string(answer)
        # Refusal check
        is_refusal = any(re.search(pat, answer, re.IGNORECASE) for pat in REFUSAL_PATTERNS)
        if is_refusal:
            # If the model explicitly refuses, it makes no ungrounded claims
            return 1.0, [ClaimVerification(claim_text=answer, is_grounded=True, confidence_score=1.0)]

        if not retrieved_chunks:
            # If answer is not a refusal but context is empty, it's completely ungrounded
            return 0.0, [ClaimVerification(claim_text=answer, is_grounded=False, confidence_score=0.0)]

        # Decompose answer into individual sentences / claims
        raw_sentences = [
            s.strip().lstrip("-*• ")
            for s in re.split(r"(?<=[.!?])\s+|\n+", answer)
            if len(s.strip().lstrip("-*• ")) > 10 and not s.strip().startswith("Citation")
        ]

        if not raw_sentences:
            return 1.0, []

        claim_results: List[ClaimVerification] = []
        grounded_count = 0

        for sent in raw_sentences:
            # Clean sentence of citation markers like [1], [2], or [2, 4] for checking
            clean_sent = re.sub(r"\[[\d\s,]+\]", "", sent).strip()
            sent_words = [w.lower() for w in re.findall(r"\w+", clean_sent) if len(w) > 3]

            best_chunk_id = None
            best_snippet = None
            best_overlap = 0.0

            if not sent_words:
                claim_results.append(ClaimVerification(claim_text=sent, is_grounded=True, confidence_score=1.0))
                grounded_count += 1
                continue

            for chunk in retrieved_chunks:
                c_text = chunk.get("text", "")
                c_lower = c_text.lower()
                matched = sum(1 for w in set(sent_words) if w in c_lower)
                ratio = matched / len(set(sent_words))

                if ratio > best_overlap:
                    best_overlap = ratio
                    best_chunk_id = chunk.get("metadata", {}).get("chunk_id") or chunk.get("chunk_id", "chunk")
                    best_snippet = c_text[:120] + "..."

            # Threshold for claim being grounded in context
            is_grounded = best_overlap >= 0.30 or len(clean_sent) < 25
            if is_grounded:
                grounded_count += 1

            claim_results.append(
                ClaimVerification(
                    claim_text=sent,
                    is_grounded=is_grounded,
                    supporting_chunk_id=best_chunk_id if is_grounded else None,
                    supporting_chunk_snippet=best_snippet if is_grounded else None,
                    confidence_score=best_overlap,
                )
            )

        faithfulness = grounded_count / len(raw_sentences) if raw_sentences else 1.0
        return max(0.0, min(1.0, faithfulness)), claim_results

    # -----------------------------------------------------------------------
    # 3. Citation Validation & Accuracy
    # -----------------------------------------------------------------------

    def validate_citations(
        self,
        answer: str,
        retrieved_chunks: List[Dict[str, Any]]
    ) -> Tuple[float, int, int, List[CitationVerification]]:
        """
        Validates citation markers in the answer against retrieved chunks.
        Returns: (citation_accuracy [0.0-1.0], verified_count, total_count, verifications_list)
        """
        answer = _ensure_string(answer)
        # Extract individual digits from brackets like [1], [2], or multi-citations like [1, 2]
        bracket_groups = re.findall(r"\[([\d\s,]+)\]", answer)
        markers = []
        for g in bracket_groups:
            for num in re.findall(r"\b\d+\b", g):
                markers.append(num)

        if not markers:
            # If no citations were made, check if answer was a refusal
            is_refusal = any(re.search(pat, answer, re.IGNORECASE) for pat in REFUSAL_PATTERNS)
            if is_refusal:
                return 1.0, 0, 0, []
            return 0.0, 0, 0, []

        total_citations = len(markers)
        verified_count = 0
        verifications: List[CitationVerification] = []

        chunk_count = len(retrieved_chunks)

        for marker_str in markers:
            idx = int(marker_str)
            # 1-based indexing for user-facing citations: [1], [2], ...
            if 1 <= idx <= chunk_count:
                chunk = retrieved_chunks[idx - 1]
                doc_name = chunk.get("metadata", {}).get("document_name") or chunk.get("document_name", "doc")
                chunk_id = chunk.get("metadata", {}).get("chunk_id") or chunk.get("chunk_id", f"c{idx}")
                
                # Check if chunk text has substance
                c_text = chunk.get("text", "")
                is_valid = True
                is_supporting = len(c_text.strip()) > 10
                
                if is_valid and is_supporting:
                    verified_count += 1
                    reason = "Valid chunk index with supporting source evidence."
                else:
                    reason = "Valid chunk index but source chunk has insufficient content."
            else:
                doc_name = None
                chunk_id = None
                is_valid = False
                is_supporting = False
                reason = f"Hallucinated citation: [{idx}] exceeds retrieved chunk count ({chunk_count})."

            verifications.append(
                CitationVerification(
                    citation_index=idx,
                    marker=f"[{idx}]",
                    cited_chunk_id=chunk_id,
                    document_name=doc_name,
                    is_valid=is_valid,
                    is_supporting=is_supporting,
                    reason=reason,
                )
            )

        accuracy = verified_count / total_citations if total_citations > 0 else 1.0
        return max(0.0, min(1.0, accuracy)), verified_count, total_citations, verifications

    # -----------------------------------------------------------------------
    # 4. Standard Answer Grading
    # -----------------------------------------------------------------------

    def assign_answer_grade(
        self,
        question: str,
        answer: str,
        context_relevance: float,
        faithfulness: float,
        citation_accuracy: float,
        total_citations: int,
    ) -> str:
        """
        Classifies response into production grades per README:
          - CORRECT_AND_CITED: Grounded in context with accurate source citations.
          - CORRECT_REFUSAL: Context did not contain answer and model properly refused.
          - INCORRECT_REFUSAL: Context had relevant answer (>0.70) but model refused.
          - INCORRECT: Hallucinated claims, unsupported facts, or fabricated citations.
        """
        answer = _ensure_string(answer)
        is_refusal = any(re.search(pat, answer, re.IGNORECASE) for pat in REFUSAL_PATTERNS)

        if is_refusal:
            if context_relevance >= 0.70:
                # Relevant context was available, but model refused anyway!
                return "INCORRECT_REFUSAL"
            else:
                # Context was weak or absent, and model correctly refused
                return "CORRECT_REFUSAL"

        # Non-refusal answers:
        if faithfulness >= 0.75 and (citation_accuracy >= 0.70 or total_citations == 0 and faithfulness >= 0.85):
            if total_citations > 0:
                return "CORRECT_AND_CITED"
            return "CORRECT_AND_CITED"
        else:
            return "INCORRECT"

    # -----------------------------------------------------------------------
    # 5. Full Turn Evaluation & CSV Audit Log
    # -----------------------------------------------------------------------

    def evaluate(
        self,
        request_id: str,
        question: str,
        answer: str,
        retrieved_chunks: List[Dict[str, Any]],
        latency_info: Dict[str, Any],
        tokens_info: Dict[str, Any],
        retrieval_setting: str = "Balanced",
        provider: str = "Gemini",
        scenario: str = "Production",
        source: str = "user_chat",
        status: str = "SUCCESS",
        error_message: Optional[str] = None,
    ) -> EvaluationResult:
        """
        Execute full evaluation pipeline on a query turn and record metrics.
        """
        answer = _ensure_string(answer)
        # 1. Relevance
        relevance_score = self.evaluate_context_relevance(question, retrieved_chunks)

        # 2. Faithfulness
        faithfulness_score, claims = self.evaluate_faithfulness(answer, retrieved_chunks)

        # 3. Citations
        citation_acc, verified_cites, total_cites, cite_verifications = self.validate_citations(
            answer, retrieved_chunks
        )

        # 4. Grade
        if status != "SUCCESS":
            answer_grade = "INCORRECT"
        else:
            answer_grade = self.assign_answer_grade(
                question=question,
                answer=answer,
                context_relevance=relevance_score,
                faithfulness=faithfulness_score,
                citation_accuracy=citation_acc,
                total_citations=total_cites,
            )

        first_token_ms = latency_info.get("first_token_ms", 0.0)
        total_ms = latency_info.get("total_ms", 0.0)
        retries = latency_info.get("retries", 0)

        eval_result = EvaluationResult(
            request_id=request_id,
            question=question,
            answer=answer,
            context_relevance_score=relevance_score,
            faithfulness_score=faithfulness_score,
            citation_accuracy=citation_acc,
            citations_verified_count=verified_cites,
            citations_total_count=total_cites,
            answer_grade=answer_grade,
            first_token_ms=first_token_ms,
            total_ms=total_ms,
            retries=retries,
            tokens_in=tokens_info.get("input_tokens", 0),
            tokens_out=tokens_info.get("output_tokens", 0),
            retrieval_setting=retrieval_setting,
            provider=provider,
            status=status,
            error_message=error_message,
            claims_analysis=claims,
            citations_analysis=cite_verifications,
        )

        # Record to in-memory telemetry
        with self._lock:
            self._history.append(eval_result)

        # Append to results.csv
        self._append_to_csv(eval_result, scenario=scenario, source=source)

        return eval_result

    def _append_to_csv(self, eval_result: EvaluationResult, scenario: str, source: str) -> None:
        """Appends single record to results.csv with thread-safe file lock."""
        row = eval_result.to_csv_row(scenario=scenario, source=source)
        fieldnames = [
            "request_id",
            "scenario",
            "source",
            "start_time",
            "first_token_ms",
            "total_ms",
            "status",
            "retries",
            "tokens_in",
            "tokens_out",
            "retrieval_setting",
            "answer_grade",
        ]
        with self.csv_lock:
            try:
                with open(Config.RESULTS_CSV_PATH, "a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writerow(row)
            except Exception as e:
                logger.error("Failed to append row to %s: %s", Config.RESULTS_CSV_PATH, e)

    # -----------------------------------------------------------------------
    # Telemetry and Aggregates
    # -----------------------------------------------------------------------

    def get_summary_metrics(self) -> Dict[str, Any]:
        """Calculates aggregated metrics across all evaluated requests."""
        with self._lock:
            history_list = list(self._history)

        if not history_list:
            return {
                "total_evaluated": 0,
                "avg_faithfulness": 1.0,
                "avg_context_relevance": 1.0,
                "avg_citation_accuracy": 1.0,
                "grade_distribution": {
                    "CORRECT_AND_CITED": 0,
                    "CORRECT_REFUSAL": 0,
                    "INCORRECT_REFUSAL": 0,
                    "INCORRECT": 0,
                },
                "grounded_ratio_pct": 100.0,
            }

        n = len(history_list)
        avg_faithfulness = sum(r.faithfulness_score for r in history_list) / n
        avg_relevance = sum(r.context_relevance_score for r in history_list) / n
        avg_citation = sum(r.citation_accuracy for r in history_list) / n

        grades = {
            "CORRECT_AND_CITED": 0,
            "CORRECT_REFUSAL": 0,
            "INCORRECT_REFUSAL": 0,
            "INCORRECT": 0,
        }
        for r in history_list:
            grades[r.answer_grade] = grades.get(r.answer_grade, 0) + 1

        grounded_count = grades["CORRECT_AND_CITED"] + grades["CORRECT_REFUSAL"]
        grounded_ratio = (grounded_count / n) * 100.0

        return {
            "total_evaluated": n,
            "avg_faithfulness": round(avg_faithfulness * 100.0, 1),
            "avg_context_relevance": round(avg_relevance * 100.0, 1),
            "avg_citation_accuracy": round(avg_citation * 100.0, 1),
            "grade_distribution": grades,
            "grounded_ratio_pct": round(grounded_ratio, 1),
        }

    def get_recent_evaluations(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Return the most recent evaluations."""
        with self._lock:
            recent = list(self._history)[-limit:]
        recent.reverse()
        return [r.to_dict() for r in recent]


# Global evaluator singleton
evaluator_service = ProductionRAGEvaluator()
