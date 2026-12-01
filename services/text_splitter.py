"""
services/text_splitter.py
----------------------------
Splits cleaned, page-tagged text into overlapping chunks suitable for
embedding, while preserving document name, page number, and a stable
chunk_id/chunk_index for citations.
"""

from typing import List, Tuple, Optional

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    except ImportError:
        class RecursiveCharacterTextSplitter:  # type: ignore
            def __init__(self, chunk_size=800, chunk_overlap=120, separators=None):
                self.chunk_size = chunk_size
                self.chunk_overlap = chunk_overlap

            def split_text(self, text: str) -> List[str]:
                if len(text) <= self.chunk_size:
                    return [text] if text.strip() else []
                chunks = []
                start = 0
                while start < len(text):
                    end = min(start + self.chunk_size, len(text))
                    # Try to break on whitespace if possible
                    if end < len(text):
                        space_idx = text.rfind(" ", start, end)
                        if space_idx > start + (self.chunk_size // 2):
                            end = space_idx
                    piece = text[start:end].strip()
                    if piece:
                        chunks.append(piece)
                    if end >= len(text):
                        break
                    start = max(start + 1, end - self.chunk_overlap)
                return chunks

from config import Config
from models.document import Chunk
from utils.helpers import new_id
from utils.logger import get_logger

logger = get_logger(__name__)

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=Config.CHUNK_SIZE,
    chunk_overlap=Config.CHUNK_OVERLAP,
)


def split_pages_into_chunks(
    pages: List[Tuple[str, int]],
    doc_id: str,
    document_name: str,
    user_id: Optional[int] = None,
    owner_username: str = "demo",
    company_name: str = "Acme Global Inc.",
    erp_domain: str = "general",
    doc_type: str = "General Document",
    fiscal_period: Optional[str] = None,
) -> List[Chunk]:
    """
    Turn a list of (page_text, page_number) into a flat list of Chunk objects,
    tagged with company multi-tenant and ERP domain metadata for zero cross-domain leakage.
    """
    chunks: List[Chunk] = []
    chunk_index = 0

    for page_text, page_number in pages:
        pieces = _splitter.split_text(page_text)
        for piece in pieces:
            if not piece.strip():
                continue
            chunk = Chunk(
                chunk_id=new_id("chunk"),
                doc_id=doc_id,
                document_name=document_name,
                page_number=page_number,
                text=piece,
                chunk_index=chunk_index,
                user_id=user_id,
                owner_username=owner_username,
                company_name=company_name,
                erp_domain=erp_domain,
                doc_type=doc_type,
                fiscal_period=fiscal_period,
            )
            chunks.append(chunk)
            chunk_index += 1

    return chunks
