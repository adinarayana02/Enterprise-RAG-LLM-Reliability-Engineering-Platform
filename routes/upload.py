"""
routes/upload.py
------------------
Handles multi-file document uploads via FastAPI UploadFile.
Delegates all processing (sizing, quota checks, loading, cleaning, chunking,
embedding, storage) to services.rag_pipeline with user tenant isolation.
"""

from typing import List
from fastapi import APIRouter, Request, UploadFile, File
from fastapi.responses import JSONResponse

from services.rag_pipeline import ingest_file, PipelineError
from utils.helpers import success_response, error_response
from utils.decorators import login_required
from utils.logger import get_logger

logger = get_logger(__name__)

upload_router = APIRouter(prefix="/api/upload", tags=["Upload"])
upload_bp = upload_router  # Backwards compatibility alias


@upload_router.post("")
@upload_router.post("/")
@login_required
async def upload_documents(request: Request, files: List[UploadFile] = File(default=[])):
    """
    Accept one or more files under the 'files' form field and process each
    through the full ingestion pipeline. Enforces user storage quotas,
    per-file size limits, and ERP domain classification.
    """
    username = request.session.get("username", "demo")
    form = await request.form()
    explicit_erp_domain = form.get("erp_domain") or None

    if not files:
        form_files = form.getlist("files")
        if form_files:
            files = [f for f in form_files if hasattr(f, "filename") and f.filename]

    if not files:
        return JSONResponse(error_response("No files were provided.", "NO_FILES"), status_code=400)

    results = []
    for file in files:
        try:
            document = ingest_file(file, username=username, erp_domain=explicit_erp_domain)
            results.append({"success": True, "document": document.to_dict()})
        except PipelineError as e:
            logger.warning("Upload failed for '%s' (user=%s): %s", getattr(file, "filename", "?"), username, e)
            results.append(
                {"success": False, "filename": getattr(file, "filename", "unknown"), "error": str(e)}
            )

    any_success = any(r["success"] for r in results)
    status_code = 200 if any_success else 400

    return JSONResponse(
        content=success_response(data=results, message="Upload processed"),
        status_code=status_code,
    )
