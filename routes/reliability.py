"""
routes/reliability.py
---------------------
Endpoints for the LLM Reliability Engineering pipeline in FastAPI:
  - Live operational telemetry (Circuit Breaker state, Queue, Concurrency, RPM, TPM)
  - Circuit Breaker manual reset
  - Stand-in Provider simulator controls
  - Dynamic reliability configuration updates
"""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from services.reliability_service import reliability_pipeline
from services.standin_provider import standin_provider
from services.llm_provider import get_active_provider, set_active_provider
from utils.helpers import success_response, error_response
from utils.decorators import login_required
from utils.logger import get_logger

logger = get_logger(__name__)

reliability_router = APIRouter(prefix="/api/reliability", tags=["Reliability"])
reliability_bp = reliability_router  # Backwards compatibility alias


@reliability_router.get("/stats")
@login_required
async def get_reliability_stats(request: Request):
    """Live operational telemetry of the reliability engineering layer."""
    telemetry = reliability_pipeline.get_telemetry()
    provider = get_active_provider()
    return success_response(data={
        "telemetry": telemetry,
        "active_provider": provider.provider_name,
        "standin_settings": {
            "base_latency_ms": standin_provider.base_latency_ms,
            "failure_rate": standin_provider.failure_rate,
            "simulate_rate_limit": standin_provider.simulate_rate_limit,
            "daily_tokens_used": standin_provider.tokens_used_today,
            "daily_budget": standin_provider.daily_token_budget,
        },
    })


@reliability_router.post("/circuit-breaker/reset")
@login_required
async def reset_circuit_breaker(request: Request):
    """Manual reset of the circuit breaker from OPEN/HALF-OPEN to CLOSED."""
    reliability_pipeline.circuit_breaker.reset()
    return success_response(message="Circuit breaker manually reset to CLOSED.")


@reliability_router.post("/config")
@login_required
async def update_reliability_config(request: Request):
    """Update tunables for rate limiter, concurrency, queue, or provider choice."""
    try:
        payload = await request.json()
    except Exception:
        payload = {}

    # Provider selection
    provider_type = payload.get("provider")
    if provider_type:
        try:
            set_active_provider(provider_type)
        except ValueError as e:
            return JSONResponse(error_response(str(e), "INVALID_PROVIDER"), status_code=400)

    # Reliability tunables
    reliability_pipeline.update_config(
        max_rpm=payload.get("max_rpm"),
        max_tpm=payload.get("max_tpm"),
        max_concurrency=payload.get("max_concurrency"),
        max_queue=payload.get("max_queue"),
        failure_threshold=payload.get("failure_threshold"),
    )

    return success_response(message="Reliability configuration updated.")


@reliability_router.post("/standin/config")
@login_required
async def update_standin_config(request: Request):
    """Update stand-in provider simulation parameters for load testing."""
    try:
        payload = await request.json()
    except Exception:
        payload = {}

    standin_provider.configure(
        base_latency_ms=payload.get("base_latency_ms"),
        failure_rate=payload.get("failure_rate"),
        simulate_rate_limit=payload.get("simulate_rate_limit"),
    )

    return success_response(
        message="Stand-in Provider simulation parameters updated.",
        data={
            "base_latency_ms": standin_provider.base_latency_ms,
            "failure_rate": standin_provider.failure_rate,
            "simulate_rate_limit": standin_provider.simulate_rate_limit,
        }
    )
