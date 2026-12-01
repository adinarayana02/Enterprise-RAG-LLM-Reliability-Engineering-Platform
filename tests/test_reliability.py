"""
tests/test_reliability.py
-------------------------
Unit tests for the LLM Reliability Engineering components:
  - Rate Limiter & Token Limiter (Sliding Window)
  - Concurrency Controller & Bounded Request Queue
  - Circuit Breaker (CLOSED, OPEN, HALF_OPEN)
  - Error Classification and Retry Manager
"""

import unittest
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.reliability_service import (
    SlidingWindowLimiter,
    ConcurrencyController,
    CircuitBreaker,
    ErrorClassifier,
    RetryManager,
    RateLimitExceededError,
    TokenLimitExceededError,
    QueueFullError,
    CircuitBreakerOpenError,
)
from models.reliability import CircuitState


class TestReliabilityEngineering(unittest.TestCase):

    def test_rate_limiter_allows_under_limit(self):
        limiter = SlidingWindowLimiter(max_rpm=5, max_tpm=10000)
        # Should permit 5 requests
        for _ in range(5):
            limiter.check_and_record(estimated_tokens=100)

        rpm, tpm, _ = limiter.get_current_usage()
        self.assertEqual(rpm, 5)
        self.assertEqual(tpm, 500)

    def test_rate_limiter_blocks_over_limit(self):
        limiter = SlidingWindowLimiter(max_rpm=3, max_tpm=10000)
        for _ in range(3):
            limiter.check_and_record(estimated_tokens=50)

        # 4th request must raise RateLimitExceededError
        with self.assertRaises(RateLimitExceededError):
            limiter.check_and_record(estimated_tokens=50)

    def test_token_limiter_blocks_over_budget(self):
        limiter = SlidingWindowLimiter(max_rpm=100, max_tpm=500, daily_budget=1000)
        limiter.check_and_record(estimated_tokens=300)
        
        # Exceeds 500 TPM
        with self.assertRaises(TokenLimitExceededError):
            limiter.check_and_record(estimated_tokens=300)

    def test_concurrency_controller_acquires_and_releases(self):
        controller = ConcurrencyController(max_concurrency=2, max_queue=5)
        self.assertTrue(controller.acquire())
        self.assertEqual(controller.active_count, 1)

        self.assertTrue(controller.acquire())
        self.assertEqual(controller.active_count, 2)

        controller.release()
        self.assertEqual(controller.active_count, 1)
        controller.release()
        self.assertEqual(controller.active_count, 0)

    def test_bounded_queue_backpressure_when_saturated(self):
        # 1 active concurrency, 1 max queue -> 3rd request rejected
        controller = ConcurrencyController(max_concurrency=1, max_queue=1)
        controller.acquire()  # Active 1
        
        # In a real situation, 2nd request is in queue, 3rd raises QueueFullError
        controller.queued_count = 1
        with self.assertRaises(QueueFullError):
            controller.acquire(timeout=0.01)

    def test_circuit_breaker_trips_to_open_on_consecutive_failures(self):
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=1.0)
        self.assertEqual(cb.state, CircuitState.CLOSED)
        self.assertTrue(cb.can_execute())

        cb.record_failure(RuntimeError("Outage 1"))
        cb.record_failure(RuntimeError("Outage 2"))
        self.assertEqual(cb.state, CircuitState.CLOSED)

        # 3rd failure trips the breaker!
        cb.record_failure(RuntimeError("Outage 3"))
        self.assertEqual(cb.state, CircuitState.OPEN)
        self.assertFalse(cb.can_execute())

    def test_circuit_breaker_probe_and_recovery(self):
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.1)
        cb.record_failure(RuntimeError("F1"))
        cb.record_failure(RuntimeError("F2"))
        self.assertEqual(cb.state, CircuitState.OPEN)

        # Wait recovery timeout
        time.sleep(0.15)
        self.assertTrue(cb.can_execute())
        self.assertEqual(cb.state, CircuitState.HALF_OPEN)

        # Probe succeeds -> CLOSED
        cb.record_success()
        self.assertEqual(cb.state, CircuitState.CLOSED)

    def test_circuit_breaker_manual_reset(self):
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=60.0)
        cb.record_failure(RuntimeError("F1"))
        cb.record_failure(RuntimeError("F2"))
        self.assertEqual(cb.state, CircuitState.OPEN)

        cb.reset()
        self.assertEqual(cb.state, CircuitState.CLOSED)
        self.assertTrue(cb.can_execute())

    def test_error_classification(self):
        self.assertTrue(ErrorClassifier.is_retryable(Exception("429 Too Many Requests")))
        self.assertTrue(ErrorClassifier.is_retryable(Exception("503 Service Unavailable")))
        self.assertTrue(ErrorClassifier.is_retryable(Exception("Request timed out")))
        self.assertFalse(ErrorClassifier.is_retryable(Exception("400 Bad Request: missing question")))
        self.assertFalse(ErrorClassifier.is_retryable(Exception("Invalid API key")))

    def test_retry_manager_retries_transient_failures(self):
        retry_mgr = RetryManager(max_retries=2, initial_backoff=0.01, backoff_factor=1.5)
        attempts = 0

        def flaky_service():
            nonlocal attempts
            attempts += 1
            if attempts < 2:
                raise RuntimeError("503 Service Temporarily Unavailable")
            return "SUCCESS"

        result, retries = retry_mgr.execute_with_retry(flaky_service)
        self.assertEqual(result, "SUCCESS")
        self.assertEqual(retries, 1)
        self.assertEqual(attempts, 2)


if __name__ == "__main__":
    unittest.main()
