"""
routes/agent.py
---------------
FastAPI endpoints for Advanced GenAI Agent Orchestration, Multi-Layer Guardrails,
Semantic Caching, SSE Streaming, and Agentic Evaluations / Red-Teaming.
"""

import json
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from services.agent_service import agent_orchestrator, semantic_cache
from services.agent_eval_service import agent_eval_service
from services.guardrails_service import guardrails_engine
from utils.decorators import login_required, current_username
from utils.helpers import success_response, error_response
from utils.logger import get_logger

logger = get_logger(__name__)

agent_router = APIRouter(tags=["Agentic GenAI, Guardrails & Agent Evals"])


def _scoped_session(raw_id: str) -> str:
    return f"{current_username()}::{raw_id or 'agent_default'}"


# ---------------------------------------------------------------------------
# Agentic Orchestration & Streaming
# ---------------------------------------------------------------------------

@agent_router.get("/api/agent/tools")
@login_required
async def list_agent_tools(request: Request):
    """List registered Enterprise Agent tools and RBAC permissions."""
    return success_response(data=agent_orchestrator.list_tools())


@agent_router.post("/api/agent/run")
@login_required
async def run_agent(request: Request):
    """Execute full multi-step Plan -> Tool -> Observe -> Reflect Agent turn."""
    try:
        payload = await request.json()
    except Exception:
        payload = {}

    question = (payload.get("question") or "").strip()
    if not question:
        return JSONResponse(error_response("Question cannot be empty.", "EMPTY_QUESTION"), status_code=400)

    session_id = _scoped_session(payload.get("session_id"))
    document_filter = payload.get("document_filter") or None
    erp_domain = payload.get("erp_domain") or None
    use_cache = bool(payload.get("use_cache", True))
    username = request.session.get("username", "demo")
    role = request.session.get("role", "user")

    try:
        result = agent_orchestrator.run(
            question=question,
            session_id=session_id,
            username=username,
            user_role=role,
            document_filter=document_filter,
            erp_domain=erp_domain,
            use_cache=use_cache,
        )
        return success_response(data=result)
    except Exception as exc:
        logger.exception("Agent execution failed")
        return JSONResponse(error_response(f"Agent execution error: {exc}", "AGENT_ERROR"), status_code=500)


@agent_router.post("/api/agent/stream")
@login_required
async def stream_agent(request: Request):
    """Server-Sent Events (SSE) stream of agent steps and final evaluated response."""
    try:
        payload = await request.json()
    except Exception:
        payload = {}

    question = (payload.get("question") or "").strip()
    if not question:
        return JSONResponse(error_response("Question cannot be empty.", "EMPTY_QUESTION"), status_code=400)

    session_id = _scoped_session(payload.get("session_id"))
    document_filter = payload.get("document_filter") or None
    erp_domain = payload.get("erp_domain") or None
    use_cache = bool(payload.get("use_cache", True))
    username = request.session.get("username", "demo")
    role = request.session.get("role", "user")

    def event_generator():
        for ev in agent_orchestrator.stream_events(
            question=question,
            session_id=session_id,
            username=username,
            user_role=role,
            document_filter=document_filter,
            erp_domain=erp_domain,
            use_cache=use_cache,
        ):
            yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'])}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@agent_router.post("/api/agent/cache/clear")
@login_required
async def clear_agent_cache(request: Request):
    """Clear semantic cache entries belonging to the current tenant user."""
    username = request.session.get("username", "demo")
    semantic_cache.clear_for_user(username)
    return success_response(message="Tenant semantic cache cleared.")


# ---------------------------------------------------------------------------
# Multi-Layer Guardrails Control & Sandbox
# ---------------------------------------------------------------------------

@agent_router.get("/api/guardrails/status")
@login_required
async def guardrails_status(request: Request):
    """Return active Guardrail policy toggles, telemetry counters, and recent violation events."""
    return success_response(data=guardrails_engine.get_telemetry())


@agent_router.post("/api/guardrails/config")
@login_required
async def update_guardrails_config(request: Request):
    """Update runtime Guardrail policy settings."""
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    updated = guardrails_engine.update_config(payload)
    return success_response(data=updated, message="Guardrail policies updated.")


@agent_router.post("/api/guardrails/check")
@login_required
async def check_guardrails_sandbox(request: Request):
    """Interactive Guardrails Sandbox: inspect any prompt or output against all 6 guardrail layers."""
    try:
        payload = await request.json()
    except Exception:
        payload = {}

    text = payload.get("text", "")
    stage = (payload.get("stage") or "input").lower()

    if stage == "output":
        sanitized, report = guardrails_engine.check_output(text, faithfulness_score=payload.get("faithfulness_score"))
    else:
        sanitized, report = guardrails_engine.check_input(text)

    return success_response(data={
        "original_text": text,
        "sanitized_text": sanitized,
        "report": report.to_dict(),
    })


# ---------------------------------------------------------------------------
# Agentic Evals & Automated Red-Teaming
# ---------------------------------------------------------------------------

@agent_router.get("/api/agent/evals/summary")
@login_required
async def get_agent_evals_summary(request: Request):
    """Return live Agent Eval scorecards, tool accuracy, semantic cache stats, and Red-Team results."""
    return success_response(data=agent_eval_service.get_summary())


@agent_router.post("/api/agent/evals/run")
@login_required
async def run_agent_eval_suite(request: Request):
    """Execute Golden Agent Eval dataset, Red-Team adversarial suite, or full combined suite."""
    try:
        payload = await request.json()
    except Exception:
        payload = {}

    suite = (payload.get("suite") or "full").lower()
    username = request.session.get("username", "demo")
    role = request.session.get("role", "user")

    output = {}
    if suite in ("red_team", "full"):
        output["red_team"] = agent_eval_service.run_red_team_suite()
    if suite in ("golden_agent", "full"):
        output["golden_agent"] = agent_eval_service.run_golden_agent_suite(username=username, user_role=role)

    if not output:
        return JSONResponse(error_response("Invalid suite. Use 'golden_agent', 'red_team', or 'full'.", "BAD_SUITE"), status_code=400)

    return success_response(data=output, message=f"Executed {suite} evaluation suite.")
