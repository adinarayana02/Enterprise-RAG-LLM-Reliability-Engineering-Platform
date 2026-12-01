"""
utils/decorators.py
----------------------
Authentication, session accessors, and template rendering for FastAPI.
Provides backwards-compatible decorators and request-scoped session tracking.
"""

from functools import wraps
from urllib.parse import urlparse
import asyncio
from typing import Optional
from contextvars import ContextVar

from fastapi import Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)

# Request-scoped context variables to allow services to access session/request state
_current_request: ContextVar[Optional[Request]] = ContextVar("_current_request", default=None)
_current_session: ContextVar[Optional[dict]] = ContextVar("_current_session", default=None)

# Jinja2 Templates engine instance using absolute directory path for serverless compatibility
templates = Jinja2Templates(directory=Config.TEMPLATES_DIR)


def custom_url_for(endpoint: str, **values) -> str:
    """
    Template url_for helper matching Flask endpoint conventions in templates.
    Handles 'static', 'auth.login', 'auth.register', 'auth.logout', etc.
    """
    if endpoint == "static":
        filename = values.get("filename") or values.get("path", "")
        return f"/static/{filename.lstrip('/')}"
    if endpoint in ("auth.login", "login"):
        next_val = values.get("next")
        return f"/login?next={next_val}" if next_val else "/login"
    if endpoint in ("auth.register", "register"):
        return "/register"
    if endpoint in ("auth.logout", "logout"):
        return "/logout"
    if endpoint in ("home.index", "index"):
        return "/"
    if endpoint in ("home.upload_page", "upload_page"):
        return "/upload-page"
    if endpoint in ("home.chat_page", "chat_page"):
        return "/chat-page"
    return f"/{endpoint.replace('.', '/')}"


# Register template globals
templates.env.globals["url_for"] = custom_url_for


def render_template(template_name: str, request: Optional[Request] = None, status_code: int = 200, **context):
    """
    Renders a Jinja2 template with FastAPI, injecting request and session.
    """
    req = request or _current_request.get()
    if req is None:
        # Create a dummy Starlette Request wrapper if none exists
        from starlette.requests import Request as SRequest
        req = SRequest({"type": "http", "method": "GET", "path": "/", "headers": []})

    sess = req.session if hasattr(req, "session") else (_current_session.get() or {})
    ctx = {
        "request": req,
        "session": sess,
        **context,
    }
    return templates.TemplateResponse(request=req, name=template_name, context=ctx, status_code=status_code)


def _is_safe_next_path(path: str) -> bool:
    """Only allow redirecting back to a relative, in-app path (avoid open redirects)."""
    if not path:
        return False
    parsed = urlparse(path)
    return not parsed.netloc and not parsed.scheme and path.startswith("/")


def login_required(func):
    """
    Route-protection decorator for FastAPI routes.
    If unauthenticated:
      - API routes (/api/...) receive a 401 JSON error.
      - Page routes are redirected to /login with ?next=...
    """
    @wraps(func)
    async def async_wrapper(*args, **kwargs):
        req = kwargs.get("request") or _current_request.get()
        sess = req.session if req and hasattr(req, "session") else (_current_session.get() or {})
        
        if not sess or "username" not in sess:
            path = req.url.path if req else ""
            if path.startswith("/api/"):
                return JSONResponse(
                    status_code=401,
                    content={"success": False, "message": "Authentication required. Please log in."}
                )
            next_url = f"/login?next={path}" if path and _is_safe_next_path(path) else "/login"
            return RedirectResponse(url=next_url, status_code=303)

        return await func(*args, **kwargs)

    @wraps(func)
    def sync_wrapper(*args, **kwargs):
        req = kwargs.get("request") or _current_request.get()
        sess = req.session if req and hasattr(req, "session") else (_current_session.get() or {})

        if not sess or "username" not in sess:
            path = req.url.path if req else ""
            if path.startswith("/api/"):
                return JSONResponse(
                    status_code=401,
                    content={"success": False, "message": "Authentication required. Please log in."}
                )
            next_url = f"/login?next={path}" if path and _is_safe_next_path(path) else "/login"
            return RedirectResponse(url=next_url, status_code=303)

        return func(*args, **kwargs)

    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    return sync_wrapper


def current_username() -> str:
    """Convenience accessor used by services that need to scope data per-user."""
    sess = _current_session.get()
    if sess and isinstance(sess, dict):
        return sess.get("username", "anonymous")
    return "anonymous"
