"""
utils/file_handler.py
----------------------
Validates and saves uploaded files. Supports both FastAPI UploadFile and
legacy FileStorage objects to ensure complete interoperability.
"""

import os
import shutil
from typing import Any
from werkzeug.utils import secure_filename

from config import Config
from utils.helpers import new_id
from utils.logger import get_logger

logger = get_logger(__name__)


class FileValidationError(Exception):
    """Raised when an uploaded file fails validation."""


def allowed_file(filename: str) -> bool:
    """Check the file extension against the whitelist in Config."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in Config.ALLOWED_EXTENSIONS


def get_extension(filename: str) -> str:
    return filename.rsplit(".", 1)[1].lower() if "." in filename else ""


def validate_file(file: Any) -> None:
    """
    Validate an incoming file before it touches disk.
    Supports FastAPI UploadFile and Werkzeug FileStorage.
    """
    if file is None:
        raise FileValidationError("No file was selected.")

    filename = getattr(file, "filename", None) or ""
    if not filename:
        raise FileValidationError("No file was selected.")

    if not allowed_file(filename):
        allowed = ", ".join(sorted(Config.ALLOWED_EXTENSIONS))
        raise FileValidationError(
            f"Unsupported file type for '{filename}'. Allowed types: {allowed}."
        )

    # Determine size without loading the whole file into memory.
    stream = getattr(file, "stream", getattr(file, "file", None))
    if stream is not None and hasattr(stream, "seek") and hasattr(stream, "tell"):
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(0)
    elif hasattr(file, "size") and file.size is not None:
        size = file.size
    else:
        size = 1  # Fallback

    if size == 0:
        raise FileValidationError(f"'{filename}' is empty.")

    if size > Config.MAX_CONTENT_LENGTH:
        max_mb = Config.MAX_CONTENT_LENGTH // (1024 * 1024)
        raise FileValidationError(f"'{filename}' exceeds the {max_mb} MB size limit.")


def save_file(file: Any) -> dict:
    """
    Validate then persist an uploaded file to the upload folder.
    Supports FastAPI UploadFile and Werkzeug FileStorage.
    """
    validate_file(file)

    Config.ensure_directories()

    raw_filename = getattr(file, "filename", "upload.dat")
    original_name = secure_filename(raw_filename)
    doc_id = new_id("doc")
    ext = get_extension(original_name)
    stored_name = f"{doc_id}.{ext}"
    stored_path = os.path.join(Config.UPLOAD_FOLDER, stored_name)

    # Persist based on object type
    if hasattr(file, "save"):
        # Werkzeug FileStorage or similar
        file.save(stored_path)
    elif hasattr(file, "file"):
        # FastAPI UploadFile
        file.file.seek(0)
        with open(stored_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    elif hasattr(file, "read"):
        file.seek(0)
        with open(stored_path, "wb") as buffer:
            buffer.write(file.read())
    else:
        raise FileValidationError(f"Unable to read file stream for '{raw_filename}'")

    size = os.path.getsize(stored_path)
    logger.info("Saved upload '%s' -> %s (%d bytes)", original_name, stored_path, size)

    return {
        "doc_id": doc_id,
        "original_name": original_name,
        "stored_path": stored_path,
        "extension": ext,
        "size_bytes": size,
    }


def delete_file(stored_path: str) -> bool:
    """Delete a stored file from disk. Returns True if it existed and was removed."""
    if stored_path and os.path.exists(stored_path):
        os.remove(stored_path)
        logger.info("Deleted file from disk: %s", stored_path)
        return True
    return False
