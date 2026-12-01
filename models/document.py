"""
models/document.py
-------------------
Data classes representing documents and their chunks as they flow through
the ingestion pipeline (upload -> load -> clean -> split -> embed -> store).

Now includes multi-tenant ownership (user_id, owner_username) to guarantee
zero cross-tenant data leakage or unauthorized access.
"""

from dataclasses import dataclass, field
from typing import List, Optional
from datetime import datetime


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


@dataclass
class Chunk:
    """A single chunk of text produced by the text splitter."""

    chunk_id: str
    doc_id: str
    document_name: str
    page_number: Optional[int]
    text: str
    chunk_index: int
    user_id: Optional[int] = None
    owner_username: str = "demo"
    company_name: str = "Acme Global Inc."
    erp_domain: str = "general"
    doc_type: str = "General Document"
    fiscal_period: Optional[str] = None

    def to_metadata(self) -> dict:
        """Metadata dict stored alongside the vector in ChromaDB."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "document_name": self.document_name,
            "page_number": self.page_number if self.page_number is not None else -1,
            "chunk_index": self.chunk_index,
            "user_id": str(self.user_id) if self.user_id is not None else "",
            "owner_username": self.owner_username,
            "company_name": self.company_name,
            "erp_domain": self.erp_domain,
            "doc_type": self.doc_type,
            "fiscal_period": self.fiscal_period or "",
        }


@dataclass
class Document:
    """Represents an uploaded document and its processing state."""

    doc_id: str
    original_name: str
    stored_path: str
    extension: str
    size_bytes: int
    user_id: Optional[int] = None
    owner_username: str = "demo"
    company_name: str = "Acme Global Inc."
    erp_domain: str = "general"
    doc_type: str = "General Document"
    fiscal_period: Optional[str] = None
    uploaded_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    status: str = "pending"  # pending | processing | processed | failed
    total_pages: int = 0
    total_chunks: int = 0
    error_message: Optional[str] = None
    summary: Optional[str] = None
    is_public: bool = False
    chunks: List[Chunk] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "user_id": self.user_id,
            "owner_username": self.owner_username,
            "company_name": self.company_name,
            "erp_domain": self.erp_domain,
            "doc_type": self.doc_type,
            "fiscal_period": self.fiscal_period,
            "original_name": self.original_name,
            "extension": self.extension,
            "size_bytes": self.size_bytes,
            "size_formatted": format_bytes(self.size_bytes),
            "uploaded_at": self.uploaded_at,
            "status": self.status,
            "total_pages": self.total_pages,
            "total_chunks": self.total_chunks,
            "error_message": self.error_message,
            "summary": self.summary,
            "is_public": self.is_public,
        }
