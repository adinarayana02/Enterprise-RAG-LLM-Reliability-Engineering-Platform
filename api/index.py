"""
api/index.py
------------
Vercel Python Serverless entrypoint exporting the FastAPI ASGI application.
Automatically activates serverless /tmp storage and lightweight embeddings mode.
"""

import os
import sys

# Ensure project root is importable when Vercel invokes api/index.py
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

os.environ.setdefault("VERCEL", "1")
os.environ.setdefault("USE_LIGHTWEIGHT_EMBEDDINGS", "true")

from app import app  # noqa: E402, F401
