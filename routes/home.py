"""
routes/home.py
---------------
Renders the main dashboard page, upload page, and chat page using FastAPI.
"""

from fastapi import APIRouter, Request

from config import validate_config
from utils.decorators import login_required, render_template

home_router = APIRouter(tags=["Home"])
home_bp = home_router  # Backwards compatibility alias


@home_router.api_route("/", methods=["GET", "HEAD"])
@login_required
async def index(request: Request):
    warnings = validate_config()
    return render_template("index.html", request=request, config_warnings=warnings)


@home_router.api_route("/upload-page", methods=["GET", "HEAD"])
@login_required
async def upload_page(request: Request):
    """Standalone upload page (the main dashboard also has an Upload tab)."""
    return render_template("upload.html", request=request)


@home_router.api_route("/chat-page", methods=["GET", "HEAD"])
@login_required
async def chat_page(request: Request):
    """Standalone chat page (the main dashboard also has a Chat tab)."""
    return render_template("chat.html", request=request)
