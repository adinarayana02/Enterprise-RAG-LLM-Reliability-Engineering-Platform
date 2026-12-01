"""
database/models.py
------------------
SQLAlchemy ORM models for production enterprise database persistence:
  - UserModel: User credentials, RBAC roles, security settings, and personal file size quotas
  - DocumentModel: Document metadata, file size tracking, tenant isolation, and processing status
  - AuditLogModel: Security and compliance audit trail of user actions
"""

from datetime import datetime
from typing import Dict, Any, Optional

from sqlalchemy import (
    Column,
    Integer,
    BigInteger,
    String,
    Text,
    Boolean,
    DateTime,
    ForeignKey,
)
from sqlalchemy.orm import declarative_base, relationship
from werkzeug.security import generate_password_hash, check_password_hash

Base = declarative_base()


def format_bytes(size_bytes: int) -> str:
    """Format bytes into human-readable string (KB, MB, GB)."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    else:
        return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"


class CompanyModel(Base):
    """
    Company / Enterprise Tenant entity for cross-company isolation in the ERP.
    """
    __tablename__ = "companies"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(128), unique=True, index=True, nullable=False)
    domain = Column(String(128), unique=True, index=True, nullable=False)
    plan = Column(String(32), default="Enterprise", nullable=False)
    industry = Column(String(64), default="Technology & Services", nullable=False)
    storage_quota_gb = Column(Integer, default=50, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    users = relationship("UserModel", back_populates="company")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "domain": self.domain,
            "plan": self.plan,
            "industry": self.industry,
            "storage_quota_gb": self.storage_quota_gb,
            "created_at": self.created_at.isoformat() + "Z" if self.created_at else "",
        }


class UserModel(Base):
    """
    User entity with hashed credentials, role-based access control (RBAC),
    company tenant scoping, department hierarchy, and personal quotas.
    """
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(64), unique=True, index=True, nullable=False)
    password_hash = Column(String(256), nullable=False)
    display_name = Column(String(128), nullable=False)
    role = Column(String(32), default="user", nullable=False)  # "user" | "admin" | "manager"
    
    # Company and Department ERP Hierarchy
    company_id = Column(Integer, ForeignKey("companies.id", ondelete="SET NULL"), nullable=True)
    company_name = Column(String(128), default="Acme Global Inc.", nullable=False)
    department = Column(String(64), default="Executive Management", nullable=False)
    
    # File sizing and storage limits per user
    max_file_size_mb = Column(Integer, default=25, nullable=False)   # Default 25 MB max per file
    storage_quota_mb = Column(Integer, default=100, nullable=False)  # Default 100 MB total quota
    
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    company = relationship("CompanyModel", back_populates="users")
    documents = relationship("DocumentModel", back_populates="owner", cascade="all, delete-orphan")

    def set_password(self, password: str) -> None:
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

    def to_dict(self) -> Dict[str, Any]:
        """Public-safe representation (never exposes password_hash)."""
        return {
            "id": self.id,
            "username": self.username,
            "display_name": self.display_name,
            "role": self.role,
            "company_id": self.company_id,
            "company_name": self.company_name,
            "department": self.department,
            "max_file_size_mb": self.max_file_size_mb,
            "storage_quota_mb": self.storage_quota_mb,
            "created_at": self.created_at.isoformat() + "Z" if self.created_at else "",
        }


class DocumentModel(Base):
    """
    Document entity ensuring strict company multi-tenant isolation, ERP domain
    categorization, byte-level tracking, and metadata persistence.
    """
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(String(64), unique=True, index=True, nullable=False)
    
    # Multi-tenant company isolation
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    owner_username = Column(String(64), index=True, nullable=False)
    company_name = Column(String(128), default="Acme Global Inc.", nullable=False)

    # ERP Domain & Document Categorization
    erp_domain = Column(String(64), default="general", index=True, nullable=False) # finance | hr | supply_chain | operations | sales | legal | general
    doc_type = Column(String(64), default="General Document", nullable=False)     # Invoice | Purchase Order | Policy | SOP | Contract | Audit
    fiscal_period = Column(String(32), nullable=True)                             # e.g. FY2026, Q3-2025

    original_name = Column(String(255), nullable=False)
    stored_path = Column(String(512), nullable=False)
    extension = Column(String(16), nullable=False)
    size_bytes = Column(BigInteger, nullable=False)  # Precise byte-level size tracking
    uploaded_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    status = Column(String(32), default="pending", nullable=False)  # pending | processing | processed | failed
    
    total_pages = Column(Integer, default=0, nullable=False)
    total_chunks = Column(Integer, default=0, nullable=False)
    error_message = Column(Text, nullable=True)
    summary = Column(Text, nullable=True)
    
    # Document privacy flag (default: strictly private to owner)
    is_public = Column(Boolean, default=False, nullable=False)

    # Relationship
    owner = relationship("UserModel", back_populates="documents")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "owner_username": self.owner_username,
            "company_name": self.company_name,
            "erp_domain": self.erp_domain,
            "doc_type": self.doc_type,
            "fiscal_period": self.fiscal_period,
            "original_name": self.original_name,
            "extension": self.extension,
            "size_bytes": self.size_bytes,
            "size_formatted": format_bytes(self.size_bytes),
            "uploaded_at": self.uploaded_at.isoformat() + "Z" if self.uploaded_at else "",
            "status": self.status,
            "total_pages": self.total_pages,
            "total_chunks": self.total_chunks,
            "error_message": self.error_message,
            "summary": self.summary,
            "is_public": self.is_public,
        }


class AuditLogModel(Base):
    """
    Audit log for security compliance tracking: document accesses,
    uploads, deletions, and authentications.
    """
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, nullable=True)
    username = Column(String(64), index=True, nullable=False)
    action = Column(String(64), index=True, nullable=False)  # "UPLOAD", "DELETE", "CHAT_QUERY", "LOGIN", "PII_REDACTED", "PROMPT_INJECTION_BLOCKED"
    details = Column(Text, nullable=True)
    ip_address = Column(String(64), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "username": self.username,
            "action": self.action,
            "details": self.details,
            "ip_address": self.ip_address,
            "created_at": self.created_at.isoformat() + "Z" if self.created_at else "",
        }


class DocumentPermissionModel(Base):
    """
    Granular Document-Level Access Control (RBAC):
    Allows document owners to grant explicit read/write permissions
    to other users or tenant members.
    """
    __tablename__ = "document_permissions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(String(64), index=True, nullable=False)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    username = Column(String(64), index=True, nullable=False)
    permission = Column(String(32), default="read", nullable=False)  # "read" | "write" | "admin"
    granted_by = Column(String(64), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "doc_id": self.doc_id,
            "user_id": self.user_id,
            "username": self.username,
            "permission": self.permission,
            "granted_by": self.granted_by,
            "created_at": self.created_at.isoformat() + "Z" if self.created_at else "",
        }


class JobModel(Base):
    """
    Persistent background job queue for async ingestion, embeddings, and benchmarks.
    """
    __tablename__ = "background_jobs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(64), unique=True, index=True, nullable=False)
    user_id = Column(Integer, nullable=True)
    username = Column(String(64), index=True, nullable=False)
    job_type = Column(String(64), index=True, nullable=False)  # "ingest_document", "benchmark_run", "reindex"
    status = Column(String(32), default="pending", nullable=False)  # "pending", "running", "completed", "failed"
    progress_pct = Column(Integer, default=0, nullable=False)
    payload_json = Column(Text, nullable=True)
    result_json = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime, nullable=True)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "username": self.username,
            "job_type": self.job_type,
            "status": self.status,
            "progress_pct": self.progress_pct,
            "payload_json": self.payload_json,
            "result_json": self.result_json,
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat() + "Z" if self.created_at else "",
            "completed_at": self.completed_at.isoformat() + "Z" if self.completed_at else None,
        }


class SemanticCacheModel(Base):
    """
    Semantic query cache to accelerate response times and eliminate repeated LLM token costs.
    """
    __tablename__ = "semantic_cache"

    id = Column(Integer, primary_key=True, autoincrement=True)
    query_hash = Column(String(64), index=True, nullable=False)
    normalized_query = Column(Text, nullable=False)
    document_filter = Column(String(255), nullable=True)
    user_filter = Column(String(64), index=True, nullable=True)
    answer = Column(Text, nullable=False)
    citations_json = Column(Text, nullable=True)
    tokens_saved = Column(Integer, default=0, nullable=False)
    hit_count = Column(Integer, default=1, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    last_hit_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_hash": self.query_hash,
            "normalized_query": self.normalized_query,
            "document_filter": self.document_filter,
            "user_filter": self.user_filter,
            "tokens_saved": self.tokens_saved,
            "hit_count": self.hit_count,
            "created_at": self.created_at.isoformat() + "Z" if self.created_at else "",
            "last_hit_at": self.last_hit_at.isoformat() + "Z" if self.last_hit_at else "",
        }
