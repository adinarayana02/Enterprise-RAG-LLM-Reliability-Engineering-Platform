"""
routes/documents.py
---------------------
Document library management and user storage quota controls in FastAPI:
  - list documents (strictly isolated per user, or global for admin)
  - delete document (with ownership permission validation)
  - storage quota inspection (used bytes, percentage, limits)
  - user file sizing configuration
  - refresh/rebuild embeddings
"""

from typing import Optional
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from services import document_registry
from services.rag_pipeline import delete_document_everywhere, ingest_file, PipelineError
from services.vector_store import reset_collection
from services.auth_service import update_user_file_settings, get_user
from utils.helpers import success_response, error_response
from utils.decorators import login_required
from utils.logger import get_logger

logger = get_logger(__name__)

documents_router = APIRouter(prefix="/api/documents", tags=["Documents"])
documents_bp = documents_router  # Backwards compatibility alias


class _DiskFileWrapper:
    """Lightweight wrapper so ingest_file can re-process files already on disk."""
    def __init__(self, file_path: str, filename: str):
        self.filename = filename
        self.file = open(file_path, "rb")

    def close(self):
        try:
            self.file.close()
        except Exception:
            pass


@documents_router.get("")
@documents_router.get("/")
@login_required
async def list_documents(request: Request, erp_domain: Optional[str] = None):
    """
    List documents strictly respecting multi-tenant privacy:
    Standard users only see their own uploaded files. Admins see all files.
    Can be filtered by ERP Domain (finance, hr, supply_chain, operations, sales, legal).
    """
    username = request.session.get("username", "demo")
    role = request.session.get("role", "user")
    is_admin = (role == "admin")

    docs = [
        d.to_dict() for d in document_registry.list_for_user(
            username=username, is_admin=is_admin, erp_domain=erp_domain
        )
    ]
    return success_response(data=docs)


@documents_router.delete("/{doc_id}")
@login_required
async def delete_document(request: Request, doc_id: str):
    """Delete document and vectors with ownership verification."""
    username = request.session.get("username", "demo")
    role = request.session.get("role", "user")
    is_admin = (role == "admin")

    try:
        deleted = delete_document_everywhere(doc_id, username=username, is_admin=is_admin)
        if not deleted:
            return JSONResponse(error_response("Document not found.", "NOT_FOUND"), status_code=404)
        return success_response(message="Document deleted.")
    except PipelineError as e:
        return JSONResponse(error_response(str(e), "FORBIDDEN"), status_code=403)


@documents_router.get("/quota")
@login_required
async def get_storage_quota(request: Request):
    """Get current user's file sizing and storage quota usage."""
    username = request.session.get("username", "demo")
    quota_info = document_registry.get_user_quota_info(username)
    return success_response(data=quota_info)


@documents_router.post("/settings")
@login_required
async def update_file_settings(request: Request):
    """Configure personal max file size limit for uploads."""
    username = request.session.get("username", "demo")
    try:
        payload = await request.json()
    except Exception:
        payload = {}

    max_size_mb = payload.get("max_file_size_mb")
    if not max_size_mb or not isinstance(max_size_mb, int):
        return JSONResponse(error_response("Valid max_file_size_mb integer is required.", "INVALID_INPUT"), status_code=400)

    try:
        updated_user = update_user_file_settings(username, max_size_mb)
        quota_info = document_registry.get_user_quota_info(username)
        return success_response(
            message=f"Max file upload size updated to {updated_user.max_file_size_mb} MB",
            data=quota_info,
        )
    except Exception as e:
        return JSONResponse(error_response(str(e), "UPDATE_FAILED"), status_code=400)


@documents_router.post("/refresh-embeddings")
@login_required
async def refresh_embeddings(request: Request):
    """
    Rebuild the vector index from files on disk with tenant identity preservation.
    """
    username = request.session.get("username", "demo")
    role = request.session.get("role", "user")
    is_admin = (role == "admin")

    docs = document_registry.list_for_user(username, is_admin=is_admin)
    reset_collection()

    rebuilt, failed = [], []
    for doc in docs:
        old_doc_id = doc.doc_id
        wrapper = None
        try:
            wrapper = _DiskFileWrapper(doc.stored_path, doc.original_name)
            ingest_file(wrapper, username=doc.owner_username, generate_summary=False)
            document_registry.remove(old_doc_id)
            rebuilt.append(doc.original_name)
        except (PipelineError, FileNotFoundError, OSError) as e:
            logger.error("Failed to rebuild embeddings for %s: %s", doc.original_name, e)
            failed.append({"name": doc.original_name, "error": str(e)})
        finally:
            if wrapper:
                wrapper.close()

    return success_response(data={"rebuilt": rebuilt, "failed": failed})
