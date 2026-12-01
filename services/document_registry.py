"""
services/document_registry.py
--------------------------------
Enterprise production document registry backed by SQLite / SQLAlchemy.
Ensures document metadata, processing status, and byte-level size tracking
are permanently stored and strictly scoped to individual users (multi-tenant privacy).
"""

from typing import List, Optional, Dict, Any
from datetime import datetime

from database.db import get_db_session
from database.models import DocumentModel, UserModel, format_bytes
from models.document import Document
from utils.logger import get_logger

logger = get_logger(__name__)


def _model_to_dto(model: DocumentModel) -> Document:
    """Convert DocumentModel to Document DTO."""
    return Document(
        doc_id=model.doc_id,
        user_id=model.user_id,
        owner_username=model.owner_username,
        company_name=getattr(model, "company_name", "Acme Global Inc."),
        erp_domain=getattr(model, "erp_domain", "general"),
        doc_type=getattr(model, "doc_type", "General Document"),
        fiscal_period=getattr(model, "fiscal_period", None),
        original_name=model.original_name,
        stored_path=model.stored_path,
        extension=model.extension,
        size_bytes=model.size_bytes,
        uploaded_at=model.uploaded_at.isoformat() + "Z" if model.uploaded_at else "",
        status=model.status,
        total_pages=model.total_pages,
        total_chunks=model.total_chunks,
        error_message=model.error_message,
        summary=model.summary,
        is_public=model.is_public,
    )


def register(document: Document) -> None:
    """Register and persist a new document in the SQLite database with ERP domain tags."""
    with get_db_session() as session:
        # Check if doc_id exists
        existing = session.query(DocumentModel).filter_by(doc_id=document.doc_id).first()
        if existing:
            existing.status = document.status
            existing.total_pages = document.total_pages
            existing.total_chunks = document.total_chunks
            existing.size_bytes = document.size_bytes
            existing.error_message = document.error_message
            existing.summary = document.summary
            if hasattr(existing, "erp_domain") and document.erp_domain:
                existing.erp_domain = document.erp_domain
            if hasattr(existing, "doc_type") and document.doc_type:
                existing.doc_type = document.doc_type
            if hasattr(existing, "fiscal_period") and document.fiscal_period:
                existing.fiscal_period = document.fiscal_period
        else:
            # If user_id wasn't set, resolve user by owner_username
            user_id = document.user_id
            company_name = document.company_name or "Acme Global Inc."
            if user_id is None:
                user = session.query(UserModel).filter_by(username=document.owner_username).first()
                if user:
                    user_id = user.id
                    company_name = user.company_name or company_name
                else:
                    user_id = 1

            record = DocumentModel(
                doc_id=document.doc_id,
                user_id=user_id,
                owner_username=document.owner_username,
                company_name=company_name,
                erp_domain=document.erp_domain or "general",
                doc_type=document.doc_type or "General Document",
                fiscal_period=document.fiscal_period,
                original_name=document.original_name,
                stored_path=document.stored_path,
                extension=document.extension,
                size_bytes=document.size_bytes,
                status=document.status,
                total_pages=document.total_pages,
                total_chunks=document.total_chunks,
                error_message=document.error_message,
                summary=document.summary,
                is_public=document.is_public,
            )
            session.add(record)
        session.commit()
        logger.info(
            "Persisted document %s (%s) [Domain: %s, Type: %s] owned by %s",
            document.original_name,
            document.doc_id,
            document.erp_domain,
            document.doc_type,
            document.owner_username,
        )


def update(doc_id: str, **fields) -> Optional[Document]:
    """Update metadata fields for a persisted document."""
    with get_db_session() as session:
        record = session.query(DocumentModel).filter_by(doc_id=doc_id).first()
        if not record:
            return None
        for key, value in fields.items():
            if hasattr(record, key):
                setattr(record, key, value)
        session.commit()
        session.refresh(record)
        return _model_to_dto(record)


def get(doc_id: str) -> Optional[Document]:
    """Retrieve document by doc_id."""
    with get_db_session() as session:
        record = session.query(DocumentModel).filter_by(doc_id=doc_id).first()
        if record:
            return _model_to_dto(record)
        return None


def get_by_name(name: str, username: Optional[str] = None) -> Optional[Document]:
    """Retrieve document by original filename, optionally scoped to user."""
    with get_db_session() as session:
        query = session.query(DocumentModel).filter_by(original_name=name)
        if username:
            query = query.filter_by(owner_username=username)
        record = query.first()
        if record:
            return _model_to_dto(record)
        return None


def remove(doc_id: str) -> bool:
    """Delete document from database."""
    with get_db_session() as session:
        record = session.query(DocumentModel).filter_by(doc_id=doc_id).first()
        if record:
            session.delete(record)
            session.commit()
            return True
        return False


def list_for_user(
    username: str,
    is_admin: bool = False,
    erp_domain: Optional[str] = None
) -> List[Document]:
    """
    List documents strictly enforcing multi-tenant privacy and optional ERP domain filtering:
    - Standard user sees ONLY their own documents (plus public ones).
    - Administrator can see all documents.
    - Can be filtered by ERP Domain (finance, hr, supply_chain, operations, sales, legal).
    """
    with get_db_session() as session:
        if is_admin:
            query = session.query(DocumentModel)
        else:
            query = session.query(DocumentModel).filter(
                (DocumentModel.owner_username == username) | (DocumentModel.is_public == True)
            )

        if erp_domain and erp_domain.lower() not in ("all", "all domains", "general corporate"):
            query = query.filter(DocumentModel.erp_domain == erp_domain.lower())

        records = query.order_by(DocumentModel.uploaded_at.desc()).all()
        return [_model_to_dto(r) for r in records]


def list_all(erp_domain: Optional[str] = None) -> List[Document]:
    """List all documents (admin / global view), optionally filtered by ERP domain."""
    with get_db_session() as session:
        query = session.query(DocumentModel)
        if erp_domain and erp_domain.lower() not in ("all", "all domains", "general corporate"):
            query = query.filter(DocumentModel.erp_domain == erp_domain.lower())
        records = query.order_by(DocumentModel.uploaded_at.desc()).all()
        return [_model_to_dto(r) for r in records]


def get_user_storage_bytes(user_id: int) -> int:
    """Compute total disk bytes consumed by user's documents."""
    with get_db_session() as session:
        docs = session.query(DocumentModel).filter_by(user_id=user_id).all()
        return sum(d.size_bytes for d in docs)


def get_user_quota_info(username: str) -> Dict[str, Any]:
    """
    Return comprehensive file sizing and quota stats for a user:
    used bytes, quota limit, percentage, and personal max file size limit.
    """
    with get_db_session() as session:
        user = session.query(UserModel).filter_by(username=username).first()
        if not user:
            return {
                "used_bytes": 0,
                "used_formatted": "0 B",
                "quota_mb": 100,
                "quota_bytes": 100 * 1024 * 1024,
                "quota_pct": 0.0,
                "max_file_size_mb": 25,
                "max_file_size_formatted": "25 MB",
                "document_count": 0,
            }

        docs = session.query(DocumentModel).filter_by(user_id=user.id).all()
        total_used_bytes = sum(d.size_bytes for d in docs)
        quota_bytes = user.storage_quota_mb * 1024 * 1024
        quota_pct = round(min(100.0, (total_used_bytes / max(quota_bytes, 1)) * 100.0), 1)

        return {
            "used_bytes": total_used_bytes,
            "used_formatted": format_bytes(total_used_bytes),
            "quota_mb": user.storage_quota_mb,
            "quota_bytes": quota_bytes,
            "quota_pct": quota_pct,
            "max_file_size_mb": user.max_file_size_mb,
            "max_file_size_formatted": f"{user.max_file_size_mb} MB",
            "document_count": len(docs),
        }


def stats(username: Optional[str] = None, is_admin: bool = False) -> dict:
    """Statistics for the dashboard cards, scoped to user or global, with ERP domain breakdown."""
    docs = list_for_user(username, is_admin) if username else list_all()
    total_docs = len(docs)
    total_pages = sum(d.total_pages for d in docs)
    total_chunks = sum(d.total_chunks for d in docs)
    total_bytes = sum(d.size_bytes for d in docs)

    processed = sum(1 for d in docs if d.status == "processed")
    failed = sum(1 for d in docs if d.status == "failed")
    processing = sum(1 for d in docs if d.status == "processing")

    # ERP domain distribution
    from services.erp_service import ERP_DOMAINS
    domain_counts: Dict[str, int] = {k: 0 for k in ERP_DOMAINS.keys()}
    for d in docs:
        dom = getattr(d, "erp_domain", "general") or "general"
        if dom in domain_counts:
            domain_counts[dom] += 1
        else:
            domain_counts["general"] += 1

    return {
        "total_documents": total_docs,
        "total_pages": total_pages,
        "total_chunks": total_chunks,
        "total_bytes": total_bytes,
        "total_size_formatted": format_bytes(total_bytes),
        "processed": processed,
        "failed": failed,
        "processing": processing,
        "erp_domain_breakdown": domain_counts,
    }
