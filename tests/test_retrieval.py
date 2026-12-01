"""
tests/test_retrieval.py
--------------------------
Tests the chunking, vector storage, and retrieval pipeline end-to-end
(without calling Gemini). Uses a temporary Chroma collection so tests
don't pollute the real database directory.
"""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from models.document import Chunk
from services.text_splitter import split_pages_into_chunks
from services import vector_store
from services.retriever import retrieve


class TestRetrievalPipeline(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._orig_dir = Config.CHROMA_PERSIST_DIR
        self._orig_col = Config.COLLECTION_NAME
        Config.CHROMA_PERSIST_DIR = self._tmpdir.name
        Config.COLLECTION_NAME = "test_collection"
        vector_store._client = None
        vector_store._collection = None

    def tearDown(self):
        Config.CHROMA_PERSIST_DIR = self._orig_dir
        Config.COLLECTION_NAME = self._orig_col
        vector_store._client = None
        vector_store._collection = None
        import gc
        gc.collect()
        self._tmpdir.cleanup()

    def test_split_pages_into_chunks_preserves_metadata(self):
        pages = [
            ("This is page one content about enterprise search.", 1),
            ("This is page two content about vector databases.", 2),
        ]
        chunks = split_pages_into_chunks(pages, doc_id="doc123", document_name="test.pdf")
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(isinstance(c, Chunk) for c in chunks))
        self.assertEqual(chunks[0].document_name, "test.pdf")
        self.assertEqual(chunks[0].page_number, 1)

    def test_add_chunks_and_similarity_search(self):
        pages = [
            ("Enterprise RAG platforms combine retrieval with generation.", 1),
            ("Bananas are a good source of potassium and fiber.", 1),
        ]
        chunks = split_pages_into_chunks(pages, doc_id="docA", document_name="mixed.txt", owner_username="demo")
        added = vector_store.add_chunks(chunks)
        self.assertEqual(added, len(chunks))

        results = vector_store.similarity_search("What is RAG used for?", top_k=1, user_filter="demo")
        self.assertEqual(len(results), 1)
        self.assertTrue("retrieval" in results[0]["text"].lower() or "rag" in results[0]["text"].lower())

    def test_delete_document_removes_its_chunks(self):
        pages = [("Some deletable content for testing removal.", 1)]
        chunks = split_pages_into_chunks(pages, doc_id="docDel", document_name="delete_me.txt", owner_username="demo")
        vector_store.add_chunks(chunks)

        deleted_count = vector_store.delete_document("docDel")
        self.assertEqual(deleted_count, len(chunks))

        stats = vector_store.collection_stats()
        self.assertEqual(stats["total_chunks"], 0)

    def test_retrieve_returns_empty_list_when_collection_empty(self):
        results = retrieve("anything at all", user_filter="demo")
        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
