"""
services/standin_provider.py
----------------------------
Configurable Stand-in Provider for The Relay.

As specified in the architecture documentation, this provider simulates:
  - Realistic request latency (p50, p95, p99 jitter).
  - Rate-limit responses (HTTP 429).
  - Token consumption tracking & daily quota exhaustion.
  - Concurrency restrictions.
  - Temporary service failures (HTTP 503).

Generates coherent, grounded answers from retrieved context with clean citations ([1], [2], etc.)
or refuses when context is missing, allowing full reliability benchmarks and
evaluation runs without consuming real API credits.
"""

import time
import random
import re
from typing import List, Dict, Any, Optional

from config import Config
from utils.token_counter import count_tokens
from utils.logger import get_logger

logger = get_logger(__name__)


class StandInRateLimitError(Exception):
    """Simulated 429 Too Many Requests."""


class StandInQuotaExhaustedError(Exception):
    """Simulated Daily Quota Exhaustion."""


class StandInServiceUnavailableError(Exception):
    """Simulated 503 Service Unavailable."""


def _to_string(val: Any) -> str:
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


class StandInProvider:
    """
    Simulation provider for load testing, reliability experiments, and local development.
    """

    def __init__(
        self,
        base_latency_ms: float = 320.0,
        failure_rate: float = 0.0,
        simulate_rate_limit: bool = False,
        daily_token_budget: int = 1000000,
    ) -> None:
        self.base_latency_ms = base_latency_ms
        self.failure_rate = failure_rate
        self.simulate_rate_limit = simulate_rate_limit
        self.daily_token_budget = daily_token_budget
        self.tokens_used_today = 0
        self.requests_count = 0

    def configure(
        self,
        base_latency_ms: Optional[float] = None,
        failure_rate: Optional[float] = None,
        simulate_rate_limit: Optional[bool] = None,
    ) -> None:
        if base_latency_ms is not None:
            self.base_latency_ms = max(10.0, float(base_latency_ms))
        if failure_rate is not None:
            self.failure_rate = max(0.0, min(1.0, float(failure_rate)))
        if simulate_rate_limit is not None:
            self.simulate_rate_limit = bool(simulate_rate_limit)
        logger.info(
            "StandInProvider reconfigured: latency=%.1fms, failure_rate=%.2f, sim_rate_limit=%s",
            self.base_latency_ms,
            self.failure_rate,
            self.simulate_rate_limit,
        )

    def _simulate_behavior(self, input_tokens: int) -> None:
        """Simulate latency and potential failure conditions."""
        self.requests_count += 1

        # Check daily quota
        if (self.tokens_used_today + input_tokens) > self.daily_token_budget:
            logger.warning("Stand-in provider: daily token quota exhausted!")
            raise StandInQuotaExhaustedError("Simulated daily token quota exhausted (429 Quota Exceeded).")

        # Simulate rate-limit error
        if self.simulate_rate_limit and (self.requests_count % 4 == 0):
            logger.warning("Stand-in provider: simulating 429 rate limit")
            raise StandInRateLimitError("Simulated provider rate limit exceeded (429 Too Many Requests).")

        # Simulate random service failure
        if self.failure_rate > 0.0 and (random.random() < self.failure_rate):
            logger.warning("Stand-in provider: simulating 503 service outage")
            raise StandInServiceUnavailableError("Simulated provider outage (503 Service Temporarily Unavailable).")

        # Simulate latency with realistic distribution (p50 with occasional p95 spike)
        jitter = random.gauss(0, self.base_latency_ms * 0.15)
        if random.random() < 0.05:
            jitter += self.base_latency_ms * 1.5
        sim_sleep = max(0.02, (self.base_latency_ms + jitter) / 1000.0)
        time.sleep(sim_sleep)

    def _clean_chunk_text(self, text: str) -> str:
        """Strip leading citation brackets, page table-of-contents dots, and artifacts."""
        cleaned = re.sub(r"^\s*\[\d+\]\s*", "", text).strip()
        cleaned = re.sub(r"\.{3,}\s*\d+", "", cleaned)  # remove '...... 54' from TOC
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def _is_summary_query(self, question: str) -> bool:
        """Check if user question is asking for an overview or summary."""
        q_lower = question.lower()
        summary_triggers = [
            "what is the document about",
            "what the document about",
            "about",
            "summary",
            "summarize",
            "overview",
            "what does this document cover",
            "what is this document",
            "main topic",
        ]
        return any(trigger in q_lower for trigger in summary_triggers)

    def generate(
        self,
        question: str,
        history: str = "",
        context: str = "",
        citation_list: str = "",
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Generate answer from context using intelligent synthesis.
        Faithfully respects context and inserts citations [1], [2] when context matches.
        """
        question = _to_string(question)
        context = _to_string(context)
        history = _to_string(history)
        citation_list = _to_string(citation_list)

        prompt_preview = f"Q: {question}\nCtx: {context[:500]}"
        in_tokens = count_tokens(prompt_preview)
        
        self._simulate_behavior(in_tokens)

        # Refusal check: If context is empty or lacks substance
        if not context or not context.strip():
            answer = "I don't know based on the provided documents."
            out_tokens = count_tokens(answer)
            self.tokens_used_today += (in_tokens + out_tokens)
            return {
                "answer": answer,
                "input_tokens": in_tokens,
                "output_tokens": out_tokens,
                "provider": "Stand-in Provider (Simulation)",
                "first_token_ms": round(self.base_latency_ms * 0.4, 2),
            }

        # Parse chunks out of the context block
        parsed_chunks = []
        raw_parts = re.split(r"\[(\d+)\]", context)
        if len(raw_parts) > 1:
            for i in range(1, len(raw_parts), 2):
                c_idx = raw_parts[i]
                c_text = self._clean_chunk_text(raw_parts[i + 1]) if (i + 1) < len(raw_parts) else ""
                if c_text:
                    parsed_chunks.append((c_idx, c_text))

        if not parsed_chunks:
            answer = "I don't know based on the provided documents."
            out_tokens = count_tokens(answer)
            self.tokens_used_today += (in_tokens + out_tokens)
            return {
                "answer": answer,
                "input_tokens": in_tokens,
                "output_tokens": out_tokens,
                "provider": "Stand-in Provider (Simulation)",
                "first_token_ms": round(self.base_latency_ms * 0.4, 2),
            }

        # Check for overview/summary queries
        if self._is_summary_query(question):
            topics = []
            for idx, text in parsed_chunks[:4]:
                # Extract the most meaningful sentence/heading
                sents = [s.strip() for s in re.split(r"[.!?\n]", text) if len(s.strip()) > 15]
                # Filter out pure table of contents lines
                informative = [s for s in sents if not re.match(r"^\d+\s*Table\s*of", s, re.I)]
                selected = informative[0] if informative else (sents[0] if sents else text[:80])
                topics.append(f"{selected} [{idx}]")

            if topics:
                answer = "Based on the provided documents, this document discusses:\n\n- " + "\n- ".join(topics)
            else:
                first_idx, first_text = parsed_chunks[0]
                answer = f"Based on the provided documents, this document covers {first_text[:140]}... [{first_idx}]"

        else:
            # Targeted question answering: match question terms
            q_terms = [w.lower() for w in re.findall(r"\w+", question) if len(w) > 3]
            matched_sentences = []

            for idx, text in parsed_chunks:
                text_lower = text.lower()
                hits = sum(1 for t in q_terms if t in text_lower)
                if hits > 0:
                    sents = [s.strip() for s in re.split(r"[.!?\n]", text) if len(s.strip()) > 15]
                    # Find sentence with highest term overlap
                    best_sent = None
                    best_sent_hits = 0
                    for s in sents:
                        s_hits = sum(1 for t in q_terms if t in s.lower())
                        if s_hits > best_sent_hits:
                            best_sent_hits = s_hits
                            best_sent = s
                    if best_sent:
                        matched_sentences.append(f"{best_sent} [{idx}]")
                    elif sents:
                        matched_sentences.append(f"{sents[0]} [{idx}]")

                    if len(matched_sentences) >= 3:
                        break

            if matched_sentences:
                answer = "Based on the retrieved context, " + ". ".join(matched_sentences) + "."
            else:
                # If no specific term overlap, take best informative sentence from top chunk
                first_idx, first_text = parsed_chunks[0]
                sents = [s.strip() for s in re.split(r"[.!?\n]", first_text) if len(s.strip()) > 15]
                lead = sents[0] if sents else first_text[:120]
                answer = f"According to the provided documents, {lead} [{first_idx}]."

        out_tokens = count_tokens(answer)
        self.tokens_used_today += (in_tokens + out_tokens)

        return {
            "answer": answer,
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "provider": "Stand-in Provider (Simulation)",
            "first_token_ms": round(self.base_latency_ms * 0.4, 2),
        }

    def summarize(self, document_text: str) -> str:
        """Simulate document summarization."""
        document_text = _to_string(document_text)
        in_tokens = count_tokens(document_text[:4000])
        self._simulate_behavior(in_tokens)
        
        cleaned = self._clean_chunk_text(document_text)
        sentences = [s.strip() for s in re.split(r"[.!?\n]", cleaned) if len(s.strip()) > 25]
        summary_leads = sentences[:3] if sentences else ["Document contains enterprise technical context."]
        return "This document covers: " + "; ".join(summary_leads) + "."

    def suggest_questions(self, document_text: str, n: int = 3) -> List[str]:
        """Simulate suggested questions generation."""
        document_text = _to_string(document_text)
        in_tokens = count_tokens(document_text[:2000])
        self._simulate_behavior(in_tokens)
        
        words = [w for w in re.findall(r"\b[A-Za-z]{5,}\b", document_text)]
        top_words = list(dict.fromkeys(words))[:6]
        
        if len(top_words) >= 3:
            return [
                f"What does this document specify regarding {top_words[0]}?",
                f"How is {top_words[1]} implemented according to the text?",
                f"What are the main requirements for {top_words[2]}?",
            ][:n]
        return [
            "What is the main objective of this document?",
            "What architecture and components are described?",
            "What are the operational requirements outlined?",
        ][:n]


# Global singleton instance
standin_provider = StandInProvider(
    base_latency_ms=Config.STANDIN_BASE_LATENCY_MS,
    failure_rate=Config.STANDIN_FAILURE_RATE,
    simulate_rate_limit=Config.STANDIN_SIMULATE_RATE_LIMIT,
    daily_token_budget=Config.DAILY_TOKEN_BUDGET,
)
