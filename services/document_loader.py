"""
services/document_loader.py
-----------------------------
Loads raw text + page-level metadata out of uploaded files.

Supports PDF, TXT, Markdown, and DOCX. Each loader returns a list
of (text, page_number) tuples so downstream splitting can preserve page
numbers for citations, regardless of source format.
"""

from typing import List, Tuple
import os

from services.text_cleaner import clean_text
from utils.logger import get_logger

logger = get_logger(__name__)


class DocumentLoadError(Exception):
    """Raised when a document cannot be read/parsed."""


def _load_pdf(path: str) -> List[Tuple[str, int]]:
    """Load a PDF, returning cleaned text per page with 1-indexed page numbers."""
    try:
        import pypdf
        reader = pypdf.PdfReader(path)
        result = []
        for i, page in enumerate(reader.pages):
            text = clean_text(page.extract_text() or "")
            if text:
                result.append((text, i + 1))
        return result
    except ImportError:
        try:
            from langchain_community.document_loaders import PyPDFLoader
            loader = PyPDFLoader(path)
            pages = loader.load()
            result = []
            for i, page in enumerate(pages):
                text = clean_text(page.page_content)
                if text:
                    result.append((text, i + 1))
            return result
        except Exception as e:
            raise DocumentLoadError(f"pypdf is required to parse PDF documents: {e}") from e


def _load_txt(path: str) -> List[Tuple[str, int]]:
    """Load a plain text file. Text files have no concept of 'pages', so page=1."""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
    except Exception:
        with open(path, "r", encoding="latin-1", errors="ignore") as f:
            raw = f.read()
    text = clean_text(raw)
    return [(text, 1)] if text else []


def _load_markdown(path: str) -> List[Tuple[str, int]]:
    """Load a Markdown file as plain text (rendered structure isn't needed for RAG)."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    text = clean_text(raw)
    return [(text, 1)] if text else []


def _load_docx(path: str) -> List[Tuple[str, int]]:
    """Load a DOCX file paragraph by paragraph."""
    try:
        import docx
    except ImportError as e:
        raise DocumentLoadError(
            "python-docx is required to read .docx files. Install it via requirements.txt."
        ) from e

    doc = docx.Document(path)
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    raw = "\n".join(parts)
    text = clean_text(raw)
    return [(text, 1)] if text else []


def _load_csv(path: str) -> List[Tuple[str, int]]:
    """Load a CSV ledger or tabular export as structured row text."""
    import csv
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f)
        headers = next(reader, None)
        if headers:
            rows.append("Columns: " + " | ".join(h.strip() for h in headers))
        for idx, row in enumerate(reader, start=1):
            if any(cell.strip() for cell in row):
                if headers and len(headers) == len(row):
                    pairs = [f"{h.strip()}: {v.strip()}" for h, v in zip(headers, row) if v.strip()]
                    rows.append(f"Row {idx}: " + ", ".join(pairs))
                else:
                    rows.append(f"Row {idx}: " + " | ".join(c.strip() for c in row))
    text = clean_text("\n".join(rows))
    return [(text, 1)] if text else []


def _load_xlsx(path: str) -> List[Tuple[str, int]]:
    """Load an Excel workbook sheet-by-sheet (1 page per worksheet) for financial/ERP reports."""
    try:
        import openpyxl
    except ImportError as e:
        raise DocumentLoadError(
            "openpyxl is required to read .xlsx spreadsheets. Install it via requirements.txt."
        ) from e

    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    pages: List[Tuple[str, int]] = []
    try:
        for idx, sheet_name in enumerate(wb.sheetnames, start=1):
            ws = wb[sheet_name]
            lines = [f"[Worksheet: {sheet_name}]"]
            for row in ws.iter_rows(values_only=True):
                vals = [str(v).strip() for v in row if v is not None and str(v).strip()]
                if vals:
                    lines.append(" | ".join(vals))
            sheet_text = clean_text("\n".join(lines))
            if sheet_text:
                pages.append((sheet_text, idx))
    finally:
        wb.close()
    return pages


_LOADERS = {
    "pdf": _load_pdf,
    "txt": _load_txt,
    "md": _load_markdown,
    "markdown": _load_markdown,
    "docx": _load_docx,
    "csv": _load_csv,
    "xlsx": _load_xlsx,
}


def load_document(path: str, extension: str) -> List[Tuple[str, int]]:
    """
    Load a document from disk, returning a list of (cleaned_text, page_number).
    """
    loader_fn = _LOADERS.get(extension.lower())
    if loader_fn is None:
        raise DocumentLoadError(f"No loader available for extension '.{extension}'.")

    try:
        pages = loader_fn(path)
    except DocumentLoadError:
        raise
    except Exception as e:
        logger.exception("Failed to load document %s", path)
        raise DocumentLoadError(f"Could not parse file: {e}") from e

    if not pages:
        raise DocumentLoadError("No extractable text was found in this document.")

    return pages
