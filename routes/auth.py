"""
routes/auth.py
----------------
FastAPI authentication routes: Login, register, logout, and current user session.
Uses signed session cookies compatible with Starlette SessionMiddleware.
"""

from typing import Optional
from fastapi import APIRouter, Request, Form
from fastapi.responses import RedirectResponse, JSONResponse

from services.auth_service import verify_credentials, register_user, AuthError
from utils.decorators import _is_safe_next_path, render_template
from utils.helpers import success_response, error_response
from utils.logger import get_logger

logger = get_logger(__name__)

auth_router = APIRouter(tags=["Auth"])
auth_bp = auth_router  # Backwards compatibility alias


@auth_router.get("/login")
async def login_get(request: Request, next: Optional[str] = None):
    if "username" in request.session:
        return RedirectResponse("/", status_code=303)
    return render_template("login.html", request=request, next_path=next, mode="login")


@auth_router.post("/login")
async def login_post(
    request: Request,
    username: str = Form(""),
    password: str = Form(""),
    next: Optional[str] = Form(None),
):
    clean_username = (username or "").strip()
    clean_password = password or ""

    try:
        user = verify_credentials(clean_username, clean_password)
    except AuthError as e:
        return render_template(
            "login.html",
            request=request,
            error=str(e),
            mode="login",
            next_path=next,
            prefill_username=clean_username,
            status_code=401,
        )

    request.session["username"] = user.username
    request.session["display_name"] = user.display_name
    request.session["role"] = user.role
    logger.info("User logged in: %s", user.username)

    if next and _is_safe_next_path(next):
        return RedirectResponse(next, status_code=303)
    return RedirectResponse("/", status_code=303)


@auth_router.get("/register")
async def register_get(request: Request):
    if "username" in request.session:
        return RedirectResponse("/", status_code=303)
    return render_template("login.html", request=request, mode="register")


@auth_router.post("/register")
async def register_post(
    request: Request,
    username: str = Form(""),
    password: str = Form(""),
    display_name: str = Form(""),
):
    clean_username = (username or "").strip()
    clean_password = password or ""
    clean_display = (display_name or "").strip()

    try:
        user = register_user(clean_username, clean_password, clean_display)
    except AuthError as e:
        return render_template(
            "login.html",
            request=request,
            error=str(e),
            mode="register",
            prefill_username=clean_username,
            status_code=400,
        )

    request.session["username"] = user.username
    request.session["display_name"] = user.display_name
    request.session["role"] = user.role
    logger.info("New user registered and logged in: %s", user.username)
    return RedirectResponse("/", status_code=303)


@auth_router.api_route("/logout", methods=["GET", "POST"])
async def logout(request: Request):
    username = request.session.get("username")
    request.session.clear()
    if username:
        logger.info("User logged out: %s", username)
    return RedirectResponse("/login", status_code=303)


@auth_router.get("/api/auth/me")
async def me(request: Request):
    """JSON endpoint to inspect current user session state."""
    if "username" not in request.session:
        return JSONResponse(error_response("Not authenticated.", "UNAUTHENTICATED"), status_code=401)
    return success_response(
        data={
            "username": request.session["username"],
            "display_name": request.session.get("display_name"),
            "role": request.session.get("role"),
        }
    )
