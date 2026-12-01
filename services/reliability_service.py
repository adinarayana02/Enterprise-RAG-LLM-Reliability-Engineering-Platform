"""
services/reliability_service.py
--------------------------------
LLM Reliability Engineering Layer for The Relay.

Implements the complete operational reliability pipeline:
  1. Rate Limiting (Token Bucket / Sliding Window for RPM)
  2. Token Limiting (TPM tracking & Daily Budget enforcement)
  3. Concurrency Controller (Bounded active in-flight requests)
  4. Bounded Request Queue with Backpressure (rejection on saturation)
  5. Circuit Breaker (CLOSED -> OPEN -> HALF-OPEN state machine)
  6. Error Classification (RETRYABLE vs NON-RETRYABLE)
  7. Retry Manager with Exponential Backoff and Full Jitter
  8. Structured Telemetry & Latency Percentiles (p50, p95, p99)
"""

import time
import random
import threading
from typing import Callable, Any, Dict, Optional, Tuple
from collections import deque
from datetime import datetime, timezone

from config import Config
from models.reliability import CircuitState, ErrorType, ReliabilityTelemetry
from utils.logger import get_logger

logger = get_logger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _now_date():
    return datetime.now(timezone.utc).date()


# ---------------------------------------------------------------------------
# Reliability Exceptions
# ---------------------------------------------------------------------------

class ReliabilityError(Exception):
    """Base exception for reliability layer interruptions."""
    def __init__(self, message: str, status_code: int = 503, error_type: ErrorType = ErrorType.NON_RETRYABLE):
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type


class RateLimitExceededError(ReliabilityError):
    def __init__(self, message: str = "Rate limit exceeded (RPM limit reached)."):
        super().__init__(message, status_code=429, error_type=ErrorType.RATE_LIMITED)


class TokenLimitExceededError(ReliabilityError):
    def __init__(self, message: str = "Token quota exceeded (TPM or Daily Budget reached)."):
        super().__init__(message, status_code=429, error_type=ErrorType.RATE_LIMITED)


class QueueFullError(ReliabilityError):
    def __init__(self, message: str = "Server request queue is full. Backpressure applied."):
        super().__init__(message, status_code=503, error_type=ErrorType.QUEUE_OVERFLOW)


class CircuitBreakerOpenError(ReliabilityError):
    def __init__(self, message: str = "Circuit breaker is OPEN. Upstream LLM provider is currently unhealthy."):
        super().__init__(message, status_code=503, error_type=ErrorType.CIRCUIT_TRIPPED)


class RequestTimeoutError(ReliabilityError):
    def __init__(self, message: str = "Request exceeded maximum timeout."):
        super().__init__(message, status_code=504, error_type=ErrorType.RETRYABLE)


# ---------------------------------------------------------------------------
# Rate Limiter & Token Limiter (Sliding Window)
# ---------------------------------------------------------------------------

class SlidingWindowLimiter:
    """Thread-safe sliding window rate and token limiter."""

    def __init__(self, max_rpm: int = 60, max_tpm: int = 60000, daily_budget: int = 1000000) -> None:
        self.max_rpm = max_rpm
        self.max_tpm = max_tpm
        self.daily_budget = daily_budget
        self._lock = threading.Lock()
        self._request_timestamps = deque()  # stores timestamp of requests
        self._token_events = deque()       # stores (timestamp, token_count)
        self.daily_tokens_consumed = 0
        self._last_day = _now_date()

    def check_and_record(self, estimated_tokens: int = 500) -> None:
        now = time.time()
        with self._lock:
            # Check daily reset
            current_day = _now_date()
            if current_day != self._last_day:
                self.daily_tokens_consumed = 0
                self._last_day = current_day

            # Clean sliding window (older than 60s)
            cutoff = now - 60.0
            while self._request_timestamps and self._request_timestamps[0] < cutoff:
                self._request_timestamps.popleft()
            while self._token_events and self._token_events[0][0] < cutoff:
                self._token_events.popleft()

            # Check RPM
            current_rpm = len(self._request_timestamps)
            if current_rpm >= self.max_rpm:
                raise RateLimitExceededError(
                    f"Rate limit exceeded: {current_rpm}/{self.max_rpm} requests in the last minute."
                )

            # Check TPM
            current_tpm = sum(t[1] for t in self._token_events)
            if (current_tpm + estimated_tokens) > self.max_tpm:
                raise TokenLimitExceededError(
                    f"Token limit exceeded: {current_tpm + estimated_tokens}/{self.max_tpm} TPM limit."
                )

            # Check Daily Budget
            if (self.daily_tokens_consumed + estimated_tokens) > self.daily_budget:
                raise TokenLimitExceededError(
                    f"Daily token budget exhausted: {self.daily_tokens_consumed}/{self.daily_budget}."
                )

            # Record
            self._request_timestamps.append(now)
            self._token_events.append((now, estimated_tokens))
            self.daily_tokens_consumed += estimated_tokens

    def get_current_usage(self) -> Tuple[int, int, int]:
        now = time.time()
        with self._lock:
            cutoff = now - 60.0
            while self._request_timestamps and self._request_timestamps[0] < cutoff:
                self._request_timestamps.popleft()
            while self._token_events and self._token_events[0][0] < cutoff:
                self._token_events.popleft()
            rpm = len(self._request_timestamps)
            tpm = sum(t[1] for t in self._token_events)
            return rpm, tpm, self.daily_tokens_consumed


# ---------------------------------------------------------------------------
# Concurrency Controller & Bounded Queue
# ---------------------------------------------------------------------------

class ConcurrencyController:
    """Manages active in-flight requests and bounded queue with backpressure."""

    def __init__(self, max_concurrency: int = 5, max_queue: int = 50) -> None:
        self.max_concurrency = max_concurrency
        self.max_queue = max_queue
        self._lock = threading.Lock()
        self.active_count = 0
        self.queued_count = 0
        self.peak_queue = 0
        self._semaphore = threading.Semaphore(max_concurrency)

    def acquire(self, timeout: float = 10.0) -> bool:
        """Attempt to join queue and acquire concurrency slot."""
        with self._lock:
            if (self.queued_count + self.active_count) >= (self.max_queue + self.max_concurrency):
                raise QueueFullError(
                    f"Bounded request queue full ({self.queued_count} queued, {self.active_count} active). "
                    "Backpressure applied."
                )
            self.queued_count += 1
            if self.queued_count > self.peak_queue:
                self.peak_queue = self.queued_count

        acquired = False
        try:
            acquired = self._semaphore.acquire(timeout=timeout)
            if not acquired:
                raise RequestTimeoutError("Timed out waiting in queue for execution slot.")
            with self._lock:
                self.queued_count -= 1
                self.active_count += 1
            return True
        except Exception:
            with self._lock:
                self.queued_count = max(0, self.queued_count - 1)
            raise

    def release(self) -> None:
        """Release concurrency slot."""
        with self._lock:
            self.active_count = max(0, self.active_count - 1)
        self._semaphore.release()


# ---------------------------------------------------------------------------
# Circuit Breaker
# ---------------------------------------------------------------------------

class CircuitBreaker:
    """
    Production-grade Circuit Breaker.
    States:
      - CLOSED: requests pass through.
      - OPEN: requests immediately trip without burdening provider.
      - HALF_OPEN: test probe allowed after recovery timeout.
    """

    def __init__(self, failure_threshold: int = 5, recovery_timeout: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.tripped_count = 0
        self.last_failure_time = 0.0
        self.last_state_change = _now_iso()
        self._lock = threading.Lock()

    def can_execute(self) -> bool:
        """Check if request is permitted to proceed."""
        with self._lock:
            now = time.time()
            if self.state == CircuitState.OPEN:
                # Check if recovery timeout has elapsed
                if (now - self.last_failure_time) >= self.recovery_timeout:
                    self.state = CircuitState.HALF_OPEN
                    self.last_state_change = _now_iso()
                    logger.info("Circuit breaker transitioning from OPEN to HALF_OPEN (probing)")
                    return True
                return False
            return True

    def record_success(self) -> None:
        with self._lock:
            if self.state == CircuitState.HALF_OPEN:
                self.state = CircuitState.CLOSED
                self.failure_count = 0
                self.last_state_change = _now_iso()
                logger.info("Circuit breaker probe succeeded! State returned to CLOSED.")
            elif self.state == CircuitState.CLOSED:
                self.failure_count = 0
            self.success_count += 1

    def record_failure(self, error: Exception) -> None:
        with self._lock:
            now = time.time()
            self.failure_count += 1
            self.last_failure_time = now
            if self.state == CircuitState.HALF_OPEN:
                self.state = CircuitState.OPEN
                self.last_state_change = _now_iso()
                logger.warning("Circuit breaker probe failed. State returned to OPEN.")
            elif self.state == CircuitState.CLOSED and self.failure_count >= self.failure_threshold:
                self.state = CircuitState.OPEN
                self.tripped_count += 1
                self.last_state_change = _now_iso()
                logger.error(
                    "Circuit breaker TRIPPED to OPEN after %d consecutive failures! Error: %s",
                    self.failure_count,
                    error,
                )

    def reset(self) -> None:
        """Manual reset to CLOSED."""
        with self._lock:
            self.state = CircuitState.CLOSED
            self.failure_count = 0
            self.last_state_change = _now_iso()
            logger.info("Circuit breaker manually reset to CLOSED.")


# ---------------------------------------------------------------------------
# Error Classifier & Retry Manager
# ---------------------------------------------------------------------------

class ErrorClassifier:
    """Classifies exceptions into retryable vs non-retryable categories."""

    @staticmethod
    def is_retryable(error: Exception) -> bool:
        msg = str(error).lower()
        # Rate limits, timeouts, temporary server outages are retryable
        if any(term in msg for term in ["429", "too many requests", "rate limit", "quota", "503", "unavailable", "timeout", "timed out", "connection"]):
            return True
        return False


class RetryManager:
    """Executes calls with bounded retries and exponential backoff with full jitter."""

    def __init__(
        self,
        max_retries: int = 3,
        initial_backoff: float = 0.5,
        backoff_factor: float = 2.0,
        max_backoff: float = 8.0,
    ) -> None:
        self.max_retries = max_retries
        self.initial_backoff = initial_backoff
        self.backoff_factor = backoff_factor
        self.max_backoff = max_backoff

    def execute_with_retry(self, func: Callable, *args, **kwargs) -> Tuple[Any, int]:
        """
        Executes func(*args, **kwargs) with bounded retries.
        Returns: (result, retries_count)
        """
        retries = 0
        backoff = self.initial_backoff

        while True:
            try:
                result = func(*args, **kwargs)
                return result, retries
            except Exception as e:
                if retries >= self.max_retries or not ErrorClassifier.is_retryable(e):
                    raise
                retries += 1
                # Full jitter backoff formula: sleep = uniform(0, min(max_backoff, base * factor^retries))
                calculated_backoff = min(self.max_backoff, backoff * (self.backoff_factor ** (retries - 1)))
                jittered_sleep = random.uniform(0.1, calculated_backoff)
                logger.warning(
                    "Retryable error '%s'. Retrying attempt %d/%d after %.2fs backoff...",
                    e,
                    retries,
                    self.max_retries,
                    jittered_sleep,
                )
                time.sleep(jittered_sleep)


# ---------------------------------------------------------------------------
# Unified Reliability Pipeline
# ---------------------------------------------------------------------------

class ReliabilityPipeline:
    """
    Central reliability engine wrapping all outbound LLM operations.
    Coordinates rate limiting, token limiting, queuing, circuit breaking,
    retries, and telemetry logging.
    """

    def __init__(self) -> None:
        self.limiter = SlidingWindowLimiter(
            max_rpm=Config.MAX_RPM,
            max_tpm=Config.MAX_TPM,
            daily_budget=Config.DAILY_TOKEN_BUDGET,
        )
        self.concurrency = ConcurrencyController(
            max_concurrency=Config.MAX_CONCURRENT_REQUESTS,
            max_queue=Config.MAX_QUEUE_SIZE,
        )
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=Config.CIRCUIT_BREAKER_FAILURE_THRESHOLD,
            recovery_timeout=Config.CIRCUIT_BREAKER_RECOVERY_TIMEOUT,
        )
        self.retry_manager = RetryManager(
            max_retries=Config.MAX_RETRIES,
            initial_backoff=Config.INITIAL_BACKOFF,
            backoff_factor=Config.BACKOFF_FACTOR,
            max_backoff=Config.MAX_BACKOFF,
        )
        self.telemetry = ReliabilityTelemetry()
        self._lock = threading.Lock()

    def update_config(
        self,
        max_rpm: Optional[int] = None,
        max_tpm: Optional[int] = None,
        max_concurrency: Optional[int] = None,
        max_queue: Optional[int] = None,
        failure_threshold: Optional[int] = None,
    ) -> None:
        """Update tunables dynamically from admin/dashboard."""
        if max_rpm is not None:
            self.limiter.max_rpm = max(1, int(max_rpm))
        if max_tpm is not None:
            self.limiter.max_tpm = max(1000, int(max_tpm))
        if max_concurrency is not None:
            self.concurrency.max_concurrency = max(1, int(max_concurrency))
        if max_queue is not None:
            self.concurrency.max_queue = max(1, int(max_queue))
        if failure_threshold is not None:
            self.circuit_breaker.failure_threshold = max(1, int(failure_threshold))
        logger.info("Reliability pipeline parameters updated")

    def execute(self, func: Callable, *args, **kwargs) -> Tuple[Any, Dict[str, Any]]:
        """
        Executes an LLM operation through the complete reliability layer.
        Returns: (result, metadata_dict)
        """
        with self._lock:
            self.telemetry.total_handled_requests += 1

        # 1. Circuit Breaker Check
        if not self.circuit_breaker.can_execute():
            with self._lock:
                self.telemetry.total_circuit_rejected_requests += 1
            raise CircuitBreakerOpenError(
                f"Circuit breaker is {self.circuit_breaker.state.value}. Request rejected to protect upstream provider."
            )

        # 2. Rate & Token Limits Check
        try:
            self.limiter.check_and_record(estimated_tokens= kwargs.get("estimated_tokens", 500))
        except (RateLimitExceededError, TokenLimitExceededError) as e:
            with self._lock:
                self.telemetry.total_rate_limited_requests += 1
            raise

        # 3. Concurrency Slot & Bounded Queue Acquisition
        try:
            self.concurrency.acquire(timeout=Config.REQUEST_TIMEOUT_SECONDS)
        except QueueFullError:
            with self._lock:
                self.telemetry.total_queue_rejected_requests += 1
            raise
        except RequestTimeoutError:
            with self._lock:
                self.telemetry.total_timeouts += 1
            raise

        # 4. Execution with Bounded Retries & Backoff
        t_start = time.perf_counter()
        retries_count = 0
        try:
            result, retries_count = self.retry_manager.execute_with_retry(func, *args, **kwargs)
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0

            # Record success
            self.circuit_breaker.record_success()
            with self._lock:
                self.telemetry.total_successful_requests += 1
                if retries_count > 0:
                    self.telemetry.total_retried_requests += 1
                self.telemetry.recent_latencies.append(elapsed_ms)
                if len(self.telemetry.recent_latencies) > 200:
                    self.telemetry.recent_latencies.pop(0)

            metadata = {
                "total_ms": round(elapsed_ms, 2),
                "retries": retries_count,
                "status": "SUCCESS",
            }
            return result, metadata

        except Exception as e:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            self.circuit_breaker.record_failure(e)
            metadata = {
                "total_ms": round(elapsed_ms, 2),
                "retries": retries_count,
                "status": "ERROR",
                "error": str(e),
            }
            raise

        finally:
            self.concurrency.release()

    def get_telemetry(self) -> Dict[str, Any]:
        """Snapshot current reliability metrics."""
        rpm, tpm, daily_tokens = self.limiter.get_current_usage()
        with self._lock:
            self.telemetry.current_circuit_state = self.circuit_breaker.state
            self.telemetry.circuit_failures_count = self.circuit_breaker.failure_count
            self.telemetry.circuit_tripped_count = self.circuit_breaker.tripped_count
            self.telemetry.last_state_change = self.circuit_breaker.last_state_change
            self.telemetry.active_concurrent_requests = self.concurrency.active_count
            self.telemetry.max_concurrent_requests = self.concurrency.max_concurrency
            self.telemetry.current_queue_depth = self.concurrency.queued_count
            self.telemetry.max_queue_depth = self.concurrency.max_queue
            self.telemetry.peak_queue_depth = self.concurrency.peak_queue
            self.telemetry.requests_this_minute = rpm
            self.telemetry.max_rpm = self.limiter.max_rpm
            self.telemetry.tokens_this_minute = tpm
            self.telemetry.max_tpm = self.limiter.max_tpm
            self.telemetry.daily_tokens_consumed = daily_tokens
            self.telemetry.daily_token_budget = self.limiter.daily_budget
            return self.telemetry.to_dict()


# Global reliability pipeline instance
reliability_pipeline = ReliabilityPipeline()
