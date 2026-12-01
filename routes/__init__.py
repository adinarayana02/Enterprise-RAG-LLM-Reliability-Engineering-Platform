"""
routes package exports for FastAPI.
Provides both router instances and _bp aliases for backwards compatibility.
"""

from routes.auth import auth_router, auth_bp
from routes.home import home_router, home_bp
from routes.upload import upload_router, upload_bp
from routes.documents import documents_router, documents_bp
from routes.chat import chat_router, chat_bp
from routes.api import api_router, api_bp
from routes.eval import eval_router, eval_bp
from routes.reliability import reliability_router, reliability_bp
from routes.agent import agent_router

__all__ = [
    "auth_router",
    "auth_bp",
    "home_router",
    "home_bp",
    "upload_router",
    "upload_bp",
    "documents_router",
    "documents_bp",
    "chat_router",
    "chat_bp",
    "api_router",
    "api_bp",
    "eval_router",
    "eval_bp",
    "reliability_router",
    "reliability_bp",
    "agent_router",
]
