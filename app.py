"""
app.py
------
FastAPI Application entry point for "The Relay" — Enterprise RAG & LLM Reliability
Engineering Platform.

Configures:
  - High-performance asynchronous FastAPI ASGI core
  - Static file mounts and Jinja2 template engine
  - Starlette session management with signed cookie isolation
  - RequestContextMiddleware for thread-safe contextvars propagation
  - All APIRouters (Auth, Home, Upload, Documents, Chat, API, Eval, Reliability)
  - Zero-latency startup pre-warming for ChromaDB and SentenceTransformers
  - Global error handlers (404, 413, 500)

Run with:
  python app.py
  or
  uvicorn app:app --host 0.0.0.0 --port 5000 --reload
"""

import sys
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from starlette.middleware.sessions import SessionMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

from config import Config, validate_config
from utils.logger import get_logger
from utils.decorators import _current_request, _current_session

from routes.auth import auth_router
from routes.home import home_router
from routes.upload import upload_router
from routes.documents import documents_router
from routes.chat import chat_router
from routes.api import api_router
from routes.eval import eval_router
from routes.reliability import reliability_router
from routes.agent import agent_router

logger = get_logger(__name__)


class RequestContextMiddleware(BaseHTTPMiddleware):
    """
    Propagates the current Request and Session into contextvars
    so services and utility helpers can access request context cleanly.
    """
    async def dispatch(self, request: Request, call_next):
        token_req = _current_request.set(request)
        sess = request.session if hasattr(request, "session") else {}
        token_sess = _current_session.set(sess)
        try:
            response = await call_next(request)
            return response
        finally:
            _current_request.reset(token_req)
            _current_session.reset(token_sess)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan events: ensure directories, validate config, and pre-warm
    vector store, embeddings, and LLM providers asynchronously in background.
    """
    import threading
    Config.ensure_directories()

    for warning in validate_config():
        logger.warning(warning)

    def _async_warmup():
        try:
            from services.vector_store import get_collection
            from services.embedding_service import embed_query
            from services.llm_provider import get_llm_provider
            get_collection()
            embed_query("warmup query")
            get_llm_provider()
            logger.info("Vector store, embeddings, and LLM pre-warmed successfully in background.")
        except Exception as e:
            logger.warning("Could not complete full background pre-warming: %s", e)

    if not Config.IS_SERVERLESS:
        warmup_thread = threading.Thread(target=_async_warmup, daemon=True, name="WarmupThread")
        warmup_thread.start()

    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="The Relay - Enterprise RAG & LLM Reliability Engineering Platform",
        description="Production-grade Document Intelligence and LLM Reliability Platform powered by FastAPI",
        version="2.0.0",
        lifespan=lifespan,
    )

    # Dictionary-like config attribute for testing and backwards-compatibility
    app.config = {
        "TESTING": False,
        "SECRET_KEY": Config.SECRET_KEY,
        "MAX_CONTENT_LENGTH": Config.MAX_CONTENT_LENGTH,
    }

    # Mount static assets using absolute directory path for Vercel serverless compatibility
    app.mount("/static", StaticFiles(directory=Config.STATIC_DIR), name="static")

    # Add Middleware in proper onion order:
    # Outer: SessionMiddleware (populates request.session)
    # Inner: RequestContextMiddleware (captures request & session into contextvars)
    app.add_middleware(
        RequestContextMiddleware,
    )
    app.add_middleware(
        SessionMiddleware,
        secret_key=Config.SECRET_KEY,
        session_cookie="session",
        max_age=14 * 24 * 3600,
        same_site="lax",
        https_only=False,
    )

    # Include APIRouters
    app.include_router(auth_router)
    app.include_router(home_router)
    app.include_router(upload_router)
    app.include_router(documents_router)
    app.include_router(chat_router)
    app.include_router(api_router)
    app.include_router(eval_router)
    app.include_router(reliability_router)
    app.include_router(agent_router)

    # Global Exception Handlers
    @app.exception_handler(404)
    async def not_found_handler(request: Request, exc):
        if request.url.path.startswith("/api/"):
            return JSONResponse(status_code=404, content={"success": False, "message": "Resource not found."})
        return JSONResponse(status_code=404, content={"success": False, "message": "Resource not found."})

    @app.exception_handler(500)
    async def server_error_handler(request: Request, exc):
        logger.exception("Unhandled server error: %s", exc)
        return JSONResponse(status_code=500, content={"success": False, "message": "Internal server error."})

    # Compatibility method for test_client
    def _test_client(self=app, **kwargs):
        from fastapi.testclient import TestClient
        client = TestClient(self, **kwargs)
        orig_request = client.request

        def wrapped_request(*args, **kw):
            resp = orig_request(*args, **kw)
            resp.get_json = resp.json
            return resp

        client.request = wrapped_request
        return client

    app.test_client = _test_client

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=5000,
        reload=Config.DEBUG,
        reload_dirs=["routes", "services", "utils", "templates", "static"],
    )
