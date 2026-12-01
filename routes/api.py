"""
routes/api.py
---------------
General-purpose API endpoints for FastAPI: dashboard statistics,
token usage/cost dashboard, and health monitoring with multi-tenant scoping.
"""

from fastapi import APIRouter, Request

from services import document_registry
from services.vector_store import collection_stats
from services.evaluation_service import evaluator_service
from services.reliability_service import reliability_pipeline
from services.llm_provider import get_active_provider
from services.erp_service import get_erp_metadata_summary, ERP_DOMAINS
from utils.token_counter import usage_tracker
from utils.helpers import success_response
from utils.decorators import login_required
from config import validate_config

api_router = APIRouter(prefix="/api", tags=["API"])
api_bp = api_router  # Backwards compatibility alias


@api_router.get("/erp/domains")
@login_required
async def get_erp_domains(request: Request):
    """Retrieve full ERP domain metadata registry for navigation & filters."""
    return success_response(data=get_erp_metadata_summary())


@api_router.get("/stats")
@login_required
async def stats(request: Request):
    """Statistics for the dashboard's stat cards, scoped to the current user."""
    username = request.session.get("username", "demo")
    role = request.session.get("role", "user")
    is_admin = (role == "admin")

    doc_stats = document_registry.stats(username=username, is_admin=is_admin)
    vector_stats = collection_stats()
    eval_stats = evaluator_service.get_summary_metrics()
    rel_telemetry = reliability_pipeline.get_telemetry()
    provider = get_active_provider()
    quota_info = document_registry.get_user_quota_info(username)

    return success_response(
        data={
            **doc_stats,
            **vector_stats,
            "quota_info": quota_info,
            "avg_faithfulness": eval_stats["avg_faithfulness"],
            "avg_context_relevance": eval_stats["avg_context_relevance"],
            "circuit_state": rel_telemetry["circuit_state"],
            "active_provider": provider.provider_name,
            "erp_domains": get_erp_metadata_summary(),
        }
    )


@api_router.get("/usage")
@login_required
async def usage(request: Request):
    """Token usage + cost estimation dashboard."""
    return success_response(data=usage_tracker.summary())


@api_router.get("/health")
async def health():
    warnings = validate_config()
    provider = get_active_provider()
    telemetry = reliability_pipeline.get_telemetry()
    return success_response(
        data={
            "status": "ok",
            "warnings": warnings,
            "provider": provider.provider_name,
            "circuit_breaker": telemetry["circuit_state"],
        }
    )
