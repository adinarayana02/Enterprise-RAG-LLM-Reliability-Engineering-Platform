"""
services/benchmark_runner.py
----------------------------
Automated Benchmarking and Load Testing Engine for The Relay.

Implements all 5 required benchmark scenarios from the platform specification:
  1. Steady Load: Baseline system performance under steady, moderate demand.
  2. Burst Load: Sudden spike of concurrent requests to evaluate queuing & concurrency.
  3. Sustained Overload: Excess demand beyond provider limits to test backpressure.
  4. Reduced RPM: Enforces lower RPM to evaluate rate-limiting & backoff retries.
  5. Daily Budget Exhaustion: Validates quota-exhaustion handling via simulation.

Records raw logical request rows to results.csv and computes full statistical reports:
  - Latency percentiles (p50, p95, p99)
  - Success rate %, Rate-limited %, Timeout %
  - Average retries per request
  - Tokens per answer & Cost per 1,000 answers
  - Answer grade distribution
"""

import time
import uuid
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Optional

from config import Config
from services.reliability_service import (
    reliability_pipeline,
    RateLimitExceededError,
    QueueFullError,
    CircuitBreakerOpenError,
    RequestTimeoutError,
)
from services.evaluation_service import evaluator_service
from services.standin_provider import standin_provider, StandInQuotaExhaustedError
from services.llm_provider import get_active_provider
from utils.token_counter import estimate_cost
from utils.logger import get_logger

logger = get_logger(__name__)

# Standard benchmark evaluation questions
BENCHMARK_PROMPTS = [
    "What are the core architectural components of this enterprise platform?",
    "Explain how semantic similarity search is performed using ChromaDB vectors.",
    "What is the function of the circuit breaker during upstream provider failures?",
    "How does the bounded request queue apply backpressure under high concurrency?",
    "Describe the difference between dense retrieval and keyword-based hybrid ranking.",
    "What metrics are used to evaluate retrieval relevance and groundedness?",
    "How does exponential backoff with full jitter reduce provider load spikes?",
    "What is the configured chunk size and overlap for document ingestion?",
]


class BenchmarkRunner:
    """Orchestrates controlled load testing and performance benchmarking."""

    def __init__(self) -> None:
        self.is_running = False
        self.current_progress: Dict[str, Any] = {
            "status": "idle",
            "scenario": None,
            "completed": 0,
            "total": 0,
            "last_result": None,
        }
        self._lock = threading.Lock()

    def run_scenario(
        self,
        scenario_name: str,
        retrieval_setting: str = "Balanced",
        request_count: int = 10,
        async_run: bool = False,
    ) -> Dict[str, Any]:
        """
        Runs one of the 5 benchmark scenarios:
        'Steady Load' | 'Burst Load' | 'Sustained Overload' | 'Reduced RPM' | 'Daily Budget Exhaustion'
        """
        with self._lock:
            if self.is_running:
                raise RuntimeError("Another benchmark scenario is currently in progress.")
            self.is_running = True
            self.current_progress = {
                "status": "running",
                "scenario": scenario_name,
                "completed": 0,
                "total": request_count,
                "start_time": time.time(),
                "last_result": None,
            }

        if async_run:
            thread = threading.Thread(
                target=self._execute_scenario_worker,
                args=(scenario_name, retrieval_setting, request_count),
                daemon=True,
            )
            thread.start()
            return {"status": "started", "scenario": scenario_name, "total": request_count}
        else:
            return self._execute_scenario_worker(scenario_name, retrieval_setting, request_count)

    def _execute_scenario_worker(
        self,
        scenario_name: str,
        retrieval_setting: str,
        request_count: int,
    ) -> Dict[str, Any]:
        """Worker thread executing the scenario requests."""
        results: List[Dict[str, Any]] = []
        start_time = time.time()

        try:
            logger.info("Starting benchmark scenario '%s' with %d requests", scenario_name, request_count)

            if scenario_name == "Burst Load":
                # Burst Load: All requests sent simultaneously across threads
                workers = min(request_count, 15)
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [
                        executor.submit(
                            self._execute_single_request,
                            scenario_name,
                            retrieval_setting,
                            BENCHMARK_PROMPTS[i % len(BENCHMARK_PROMPTS)],
                        )
                        for i in range(request_count)
                    ]
                    for fut in as_completed(futures):
                        res = fut.result()
                        results.append(res)
                        with self._lock:
                            self.current_progress["completed"] = len(results)

            elif scenario_name == "Sustained Overload":
                # Sustained Overload: Rapid flood exceeding concurrency limit and queue
                workers = 20
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [
                        executor.submit(
                            self._execute_single_request,
                            scenario_name,
                            retrieval_setting,
                            BENCHMARK_PROMPTS[i % len(BENCHMARK_PROMPTS)],
                        )
                        for i in range(request_count)
                    ]
                    for fut in as_completed(futures):
                        res = fut.result()
                        results.append(res)
                        with self._lock:
                            self.current_progress["completed"] = len(results)

            elif scenario_name == "Reduced RPM":
                # Reduced RPM: Temporarily throttle rate limiter to test 429 & backoff
                original_rpm = reliability_pipeline.limiter.max_rpm
                reliability_pipeline.limiter.max_rpm = 15  # Throttled to 15 RPM
                try:
                    for i in range(request_count):
                        res = self._execute_single_request(
                            scenario_name,
                            retrieval_setting,
                            BENCHMARK_PROMPTS[i % len(BENCHMARK_PROMPTS)],
                        )
                        results.append(res)
                        with self._lock:
                            self.current_progress["completed"] = len(results)
                        time.sleep(0.1)
                finally:
                    reliability_pipeline.limiter.max_rpm = original_rpm

            elif scenario_name == "Daily Budget Exhaustion":
                # Daily Budget Exhaustion: Simulates quota consumption trip
                orig_budget = standin_provider.daily_token_budget
                standin_provider.daily_token_budget = 1500  # Low budget to trigger trip
                try:
                    for i in range(request_count):
                        res = self._execute_single_request(
                            scenario_name,
                            retrieval_setting,
                            BENCHMARK_PROMPTS[i % len(BENCHMARK_PROMPTS)],
                        )
                        results.append(res)
                        with self._lock:
                            self.current_progress["completed"] = len(results)
                        time.sleep(0.15)
                finally:
                    standin_provider.daily_token_budget = orig_budget

            else:
                # Default: Steady Load (controlled pace to establish baseline)
                for i in range(request_count):
                    res = self._execute_single_request(
                        "Steady Load",
                        retrieval_setting,
                        BENCHMARK_PROMPTS[i % len(BENCHMARK_PROMPTS)],
                    )
                    results.append(res)
                    with self._lock:
                        self.current_progress["completed"] = len(results)
                    time.sleep(0.2)  # Steady interval

            total_duration = time.time() - start_time
            summary = self._calculate_benchmark_summary(scenario_name, results, total_duration)

            with self._lock:
                self.is_running = False
                self.current_progress = {
                    "status": "completed",
                    "scenario": scenario_name,
                    "completed": request_count,
                    "total": request_count,
                    "duration_seconds": round(total_duration, 2),
                    "last_result": summary,
                }

            return summary

        except Exception as e:
            logger.exception("Benchmark scenario execution failed")
            with self._lock:
                self.is_running = False
                self.current_progress = {
                    "status": "error",
                    "scenario": scenario_name,
                    "error": str(e),
                }
            raise

    def _execute_single_request(
        self,
        scenario: str,
        retrieval_setting: str,
        question: str,
    ) -> Dict[str, Any]:
        """Executes a single benchmark request through the reliability and eval layers."""
        request_id = f"bench_{uuid.uuid4().hex[:8]}"
        t_start = time.perf_counter()

        # Simulated context chunks for benchmark reproducibility
        mock_chunks = [
            {
                "text": "The Relay uses sentence-transformers for generating 384-dimensional vector embeddings stored in ChromaDB.",
                "metadata": {"document_name": "architecture.pdf", "page_number": 1, "chunk_id": "c1"},
                "similarity": 0.92,
            },
            {
                "text": "The LLM Reliability Engineering pipeline introduces rate limiting, concurrency controllers, and bounded queues with backpressure.",
                "metadata": {"document_name": "reliability_spec.pdf", "page_number": 2, "chunk_id": "c2"},
                "similarity": 0.88,
            },
            {
                "text": "Circuit breaker monitors upstream provider health, switching from CLOSED to OPEN after consecutive failures.",
                "metadata": {"document_name": "reliability_spec.pdf", "page_number": 3, "chunk_id": "c3"},
                "similarity": 0.85,
            },
        ]
        context_block = "[1] " + mock_chunks[0]["text"] + "\n\n[2] " + mock_chunks[1]["text"] + "\n\n[3] " + mock_chunks[2]["text"]

        provider = get_active_provider()
        status = "SUCCESS"
        error_msg = None
        retries = 0
        answer = ""
        tokens_in = 350
        tokens_out = 150
        first_token_ms = 120.0

        try:
            # Route through the reliability pipeline
            gen_result, rel_meta = reliability_pipeline.execute(
                provider.generate_answer,
                question=question,
                history="",
                context=context_block,
                citation_list="[1] architecture.pdf p.1\n[2] reliability_spec.pdf p.2\n[3] reliability_spec.pdf p.3",
            )
            answer = gen_result.get("answer", "")
            tokens_in = gen_result.get("input_tokens", 350)
            tokens_out = gen_result.get("output_tokens", 150)
            first_token_ms = gen_result.get("first_token_ms", 120.0)
            retries = rel_meta.get("retries", 0)

        except RateLimitExceededError as e:
            status = "RATE_LIMITED"
            error_msg = str(e)
            answer = "Rate limit exceeded (429)."
        except QueueFullError as e:
            status = "QUEUE_OVERFLOW"
            error_msg = str(e)
            answer = "Server queue full (503 Backpressure)."
        except CircuitBreakerOpenError as e:
            status = "CIRCUIT_OPEN"
            error_msg = str(e)
            answer = "Circuit breaker is OPEN (503 Service Unavailable)."
        except (RequestTimeoutError, TimeoutError) as e:
            status = "TIMEOUT"
            error_msg = str(e)
            answer = "Request timed out."
        except StandInQuotaExhaustedError as e:
            status = "QUOTA_EXHAUSTED"
            error_msg = str(e)
            answer = "Daily token budget exhausted (429)."
        except Exception as e:
            status = "ERROR"
            error_msg = str(e)
            answer = f"Error: {e}"

        total_ms = (time.perf_counter() - t_start) * 1000.0

        # Evaluate and write to results.csv
        eval_result = evaluator_service.evaluate(
            request_id=request_id,
            question=question,
            answer=answer,
            retrieved_chunks=mock_chunks,
            latency_info={
                "first_token_ms": first_token_ms,
                "total_ms": total_ms,
                "retries": retries,
            },
            tokens_info={"input_tokens": tokens_in, "output_tokens": tokens_out},
            retrieval_setting=retrieval_setting,
            provider=provider.provider_name,
            scenario=scenario,
            source="benchmark_suite",
            status=status,
            error_message=error_msg,
        )

        return eval_result.to_dict()

    def _calculate_benchmark_summary(
        self,
        scenario_name: str,
        results: List[Dict[str, Any]],
        total_duration: float,
    ) -> Dict[str, Any]:
        """Calculates full statistical benchmark summary."""
        n = len(results)
        if not n:
            return {"scenario": scenario_name, "total_requests": 0}

        successes = [r for r in results if r["status"] == "SUCCESS"]
        rate_limited = [r for r in results if r["status"] in ("RATE_LIMITED", "QUOTA_EXHAUSTED")]
        timeouts = [r for r in results if r["status"] == "TIMEOUT"]

        # Latencies
        latencies = sorted(r["total_ms"] for r in results)
        first_tokens = sorted(r["first_token_ms"] for r in results)

        p50_total = latencies[int(n * 0.50)]
        p95_total = latencies[min(int(n * 0.95), n - 1)]
        p99_total = latencies[min(int(n * 0.99), n - 1)]

        p50_first = first_tokens[int(n * 0.50)]
        p95_first = first_tokens[min(int(n * 0.95), n - 1)]
        p99_first = first_tokens[min(int(n * 0.99), n - 1)]

        total_retries = sum(r["retries"] for r in results)
        avg_retries = total_retries / n

        total_tokens_in = sum(r["tokens_in"] for r in results)
        total_tokens_out = sum(r["tokens_out"] for r in results)
        avg_tokens_per_answer = (total_tokens_in + total_tokens_out) / n

        # Cost estimate per 1000 answers
        cost_for_n = estimate_cost(total_tokens_in, total_tokens_out)
        cost_per_1k = (cost_for_n / n) * 1000.0 if n > 0 else 0.0

        # Answer grades
        grade_counts = {}
        for r in results:
            g = r.get("answer_grade", "INCORRECT")
            grade_counts[g] = grade_counts.get(g, 0) + 1

        rpm_achieved = (n / total_duration) * 60.0 if total_duration > 0 else 0.0

        return {
            "scenario": scenario_name,
            "total_requests": n,
            "successful_requests": len(successes),
            "success_rate_pct": round((len(successes) / n) * 100.0, 1),
            "rate_limited_count": len(rate_limited),
            "rate_limited_pct": round((len(rate_limited) / n) * 100.0, 1),
            "timeout_count": len(timeouts),
            "timeout_pct": round((len(timeouts) / n) * 100.0, 1),
            "rpm_achieved": round(rpm_achieved, 1),
            "total_duration_sec": round(total_duration, 2),
            "average_retries": round(avg_retries, 2),
            "peak_queue_length": reliability_pipeline.concurrency.peak_queue,
            "latency_total_p50_ms": round(p50_total, 1),
            "latency_total_p95_ms": round(p95_total, 1),
            "latency_total_p99_ms": round(p99_total, 1),
            "latency_first_token_p50_ms": round(p50_first, 1),
            "latency_first_token_p95_ms": round(p95_first, 1),
            "latency_first_token_p99_ms": round(p99_first, 1),
            "avg_tokens_per_answer": round(avg_tokens_per_answer, 1),
            "estimated_cost_per_1000_answers_usd": round(cost_per_1k, 4),
            "grade_distribution": grade_counts,
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.current_progress)


# Global benchmark runner singleton
benchmark_runner = BenchmarkRunner()
