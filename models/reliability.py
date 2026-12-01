"""
models/reliability.py
---------------------
Data classes and enums for LLM reliability engineering:
Circuit Breaker states, reliability configuration, and operational telemetry.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any, List
from datetime import datetime, timezone


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class CircuitState(str, Enum):
    CLOSED = "CLOSED"      # Normal operation: traffic flows through
    OPEN = "OPEN"          # Tripped: requests fail immediately or fallback
    HALF_OPEN = "HALF_OPEN"  # Recovery testing: probe requests allowed


class ErrorType(str, Enum):
    RETRYABLE = "RETRYABLE"          # e.g., 429 Too Many Requests, 503 Unavailable, Timeout
    NON_RETRYABLE = "NON_RETRYABLE"  # e.g., 400 Bad Request, 401 Unauthorized, Model Not Found
    CIRCUIT_TRIPPED = "CIRCUIT_TRIPPED"
    QUEUE_OVERFLOW = "QUEUE_OVERFLOW"
    RATE_LIMITED = "RATE_LIMITED"


@dataclass
class ReliabilityTelemetry:
    """Live operational telemetry of the reliability engineering layer."""
    current_circuit_state: CircuitState = CircuitState.CLOSED
    circuit_failures_count: int = 0
    circuit_success_count: int = 0
    circuit_tripped_count: int = 0
    last_state_change: str = field(default_factory=_utcnow_iso)
    
    # Concurrency and queue
    active_concurrent_requests: int = 0
    max_concurrent_requests: int = 5
    current_queue_depth: int = 0
    max_queue_depth: int = 50
    peak_queue_depth: int = 0
    
    # Rate and token limits
    requests_this_minute: int = 0
    max_rpm: int = 60
    tokens_this_minute: int = 0
    max_tpm: int = 60000
    daily_tokens_consumed: int = 0
    daily_token_budget: int = 1000000
    
    # Totals
    total_handled_requests: int = 0
    total_successful_requests: int = 0
    total_rate_limited_requests: int = 0
    total_retried_requests: int = 0
    total_circuit_rejected_requests: int = 0
    total_queue_rejected_requests: int = 0
    total_timeouts: int = 0
    
    # Latencies in milliseconds
    recent_latencies: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        lats = sorted(self.recent_latencies) if self.recent_latencies else [0.0]
        n = len(lats)
        p50 = lats[int(n * 0.50)] if n else 0.0
        p95 = lats[min(int(n * 0.95), n - 1)] if n else 0.0
        p99 = lats[min(int(n * 0.99), n - 1)] if n else 0.0
        
        success_rate = (
            (self.total_successful_requests / self.total_handled_requests * 100)
            if self.total_handled_requests > 0
            else 100.0
        )
        rate_limited_pct = (
            (self.total_rate_limited_requests / self.total_handled_requests * 100)
            if self.total_handled_requests > 0
            else 0.0
        )
        timeout_pct = (
            (self.total_timeouts / self.total_handled_requests * 100)
            if self.total_handled_requests > 0
            else 0.0
        )

        return {
            "circuit_state": self.current_circuit_state.value,
            "circuit_failures": self.circuit_failures_count,
            "circuit_tripped_count": self.circuit_tripped_count,
            "last_state_change": self.last_state_change,
            "active_concurrency": self.active_concurrent_requests,
            "max_concurrency": self.max_concurrent_requests,
            "current_queue_depth": self.current_queue_depth,
            "max_queue_depth": self.max_queue_depth,
            "peak_queue_depth": self.peak_queue_depth,
            "rpm_current": self.requests_this_minute,
            "rpm_limit": self.max_rpm,
            "tpm_current": self.tokens_this_minute,
            "tpm_limit": self.max_tpm,
            "daily_tokens": self.daily_tokens_consumed,
            "daily_budget": self.daily_token_budget,
            "total_requests": self.total_handled_requests,
            "success_rate_pct": round(success_rate, 2),
            "rate_limited_pct": round(rate_limited_pct, 2),
            "timeout_pct": round(timeout_pct, 2),
            "latency_p50_ms": round(p50, 2),
            "latency_p95_ms": round(p95, 2),
            "latency_p99_ms": round(p99, 2),
        }
