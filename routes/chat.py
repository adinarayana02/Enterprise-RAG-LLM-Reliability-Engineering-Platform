"""
routes/chat.py
----------------
FastAPI Chat endpoints: ask a question (runs the full RAG pipeline), clear a
session's history, and export chat history.
Enforces multi-tenant data privacy so users can only query their own documents.
"""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from services.rag_pipeline import answer_question, PipelineError
from services.memory import clear_session, export_session
from utils.helpers import success_response, error_response
from utils.decorators import login_required, current_username
from utils.logger import get_logger

logger = get_logger(__name__)

chat_router = APIRouter(prefix="/api/chat", tags=["Chat"])
chat_bp = chat_router  # Backwards compatibility alias


def _scoped_session_id(raw_session_id: str) -> str:
    """Namespace a client-provided tab session id under the current user."""
    return f"{current_username()}::{raw_session_id or 'default'}"


@chat_router.post("/ask")
@login_required
async def ask(request: Request):
    """
    Execute multi-tenant RAG query. Searches only documents owned by the
    authenticated user (unless admin).
    """
    try:
        payload = await request.json()
    except Exception:
        payload = {}

    question = (payload.get("question") or "").strip()
    session_id = _scoped_session_id(payload.get("session_id"))
    document_filter = payload.get("document_filter") or None
    erp_domain = payload.get("erp_domain") or None
    agent_mode = bool(payload.get("agent_mode", False))

    username = request.session.get("username", "demo")
    role = request.session.get("role", "user")
    is_admin = (role == "admin")

    if not question:
        return JSONResponse(error_response("Question cannot be empty.", "EMPTY_QUESTION"), status_code=400)

    try:
        if agent_mode:
            from services.agent_service import agent_orchestrator
            result = agent_orchestrator.run(
                question=question,
                session_id=session_id,
                username=username,
                user_role=role,
                document_filter=document_filter,
                erp_domain=erp_domain,
            )
            return success_response(data=result)

        result = answer_question(
            question,
            session_id,
            document_filter=document_filter,
            user_filter=username,
            is_admin=is_admin,
            erp_domain=erp_domain,
        )
        return success_response(data=result)
    except PipelineError as e:
        logger.warning("Chat pipeline error: %s", e)
        return JSONResponse(error_response(str(e), "PIPELINE_ERROR"), status_code=400)
    except Exception as e:
        logger.exception("Unexpected chat error")
        return JSONResponse(error_response(f"Unexpected server error: {e}", "SERVER_ERROR"), status_code=500)


@chat_router.post("/clear")
@login_required
async def clear(request: Request):
    try:
        payload = await request.json()
    except Exception:
        payload = {}

    session_id = _scoped_session_id(payload.get("session_id"))
    clear_session(session_id)
    return success_response(message="Chat history cleared.")


@chat_router.get("/export")
@login_required
async def export(request: Request, session_id: str = "default"):
    scoped_id = _scoped_session_id(session_id)
    data = export_session(scoped_id)
    return success_response(data=data)
