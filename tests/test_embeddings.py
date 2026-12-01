"""
tests/test_embeddings.py
--------------------------
Tests for the embedding service.
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.embedding_service import embed_texts, embed_query


class TestEmbeddings(unittest.TestCase):

    def test_embed_query_returns_vector(self):
        vector = embed_query("What is retrieval-augmented generation?")
        self.assertIsInstance(vector, list)
        self.assertGreater(len(vector), 0)
        self.assertTrue(all(isinstance(x, float) for x in vector[:5]))

    def test_embed_texts_returns_one_vector_per_input(self):
        texts = [
            "Enterprise RAG platform",
            "Vector databases store embeddings",
            "Gemini is a large language model",
        ]
        vectors = embed_texts(texts)
        self.assertEqual(len(vectors), len(texts))
        dims = {len(v) for v in vectors}
        self.assertEqual(len(dims), 1)

    def test_embeddings_are_normalized(self):
        vector = embed_query("normalization test")
        norm = math.sqrt(sum(x * x for x in vector))
        self.assertLess(abs(norm - 1.0), 0.05)


if __name__ == "__main__":
    unittest.main()
