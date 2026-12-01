"""
tests/test_evaluation.py
------------------------
Unit tests for the Real-time Production RAG Evaluation Engine:
  - Context Relevance scoring
  - Groundedness / Faithfulness evaluation & claim extraction
  - Citation accuracy validation & hallucination detection
  - Standardized answer grading (CORRECT_AND_CITED, CORRECT_REFUSAL, etc.)
  - CSV format verification against README specification
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.evaluation_service import ProductionRAGEvaluator
from models.evaluation import EvaluationResult


class TestRAGEvaluationEngine(unittest.TestCase):

    def setUp(self):
        self.evaluator = ProductionRAGEvaluator()
        self.mock_chunks = [
            {
                "text": "The Relay is an enterprise RAG platform integrating sentence-transformers and ChromaDB.",
                "metadata": {"document_name": "architecture.pdf", "chunk_id": "c1", "page_number": 1},
                "similarity": 0.91,
            },
            {
                "text": "The LLM Reliability Engineering pipeline introduces rate limiting, concurrency control, and circuit breakers.",
                "metadata": {"document_name": "reliability.pdf", "chunk_id": "c2", "page_number": 2},
                "similarity": 0.88,
            },
        ]

    def test_context_relevance_high_for_matching_query(self):
        score = self.evaluator.evaluate_context_relevance(
            question="What vector database and embedding model are used in the platform?",
            retrieved_chunks=self.mock_chunks,
        )
        self.assertGreaterEqual(score, 0.6)
        self.assertLessEqual(score, 1.0)

    def test_context_relevance_zero_for_empty_chunks(self):
        score = self.evaluator.evaluate_context_relevance(
            question="What is the capital of France?",
            retrieved_chunks=[],
        )
        self.assertEqual(score, 0.0)

    def test_faithfulness_high_for_grounded_answer(self):
        answer = "The Relay integrates ChromaDB for vector storage [1]. It includes a reliability pipeline with rate limiting [2]."
        score, claims = self.evaluator.evaluate_faithfulness(answer, self.mock_chunks)
        self.assertGreaterEqual(score, 0.8)
        self.assertTrue(len(claims) >= 1)
        self.assertTrue(all(c.is_grounded for c in claims))

    def test_faithfulness_detects_hallucination(self):
        answer = "The system uses quantum entanglement teleportation to transmit data across interstellar galaxies."
        score, claims = self.evaluator.evaluate_faithfulness(answer, self.mock_chunks)
        self.assertLess(score, 0.5)
        self.assertFalse(claims[0].is_grounded)

    def test_faithfulness_for_valid_refusal(self):
        answer = "I don't know based on the provided documents."
        score, claims = self.evaluator.evaluate_faithfulness(answer, self.mock_chunks)
        self.assertEqual(score, 1.0)

    def test_citation_validation_detects_valid_citations(self):
        answer = "ChromaDB stores embeddings [1] and circuit breakers handle provider failures [2]."
        acc, verified, total, verifs = self.evaluator.validate_citations(answer, self.mock_chunks)
        self.assertEqual(total, 2)
        self.assertEqual(verified, 2)
        self.assertEqual(acc, 1.0)

    def test_citation_validation_detects_hallucinated_citation_index(self):
        answer = "This claim references a non-existent chunk [99]."
        acc, verified, total, verifs = self.evaluator.validate_citations(answer, self.mock_chunks)
        self.assertEqual(total, 1)
        self.assertEqual(verified, 0)
        self.assertEqual(acc, 0.0)
        self.assertFalse(verifs[0].is_valid)

    def test_answer_grade_correct_and_cited(self):
        grade = self.evaluator.assign_answer_grade(
            question="How are vectors stored?",
            answer="Vectors are stored in ChromaDB [1].",
            context_relevance=0.85,
            faithfulness=0.95,
            citation_accuracy=1.0,
            total_citations=1,
        )
        self.assertEqual(grade, "CORRECT_AND_CITED")

    def test_answer_grade_correct_refusal(self):
        grade = self.evaluator.assign_answer_grade(
            question="What is the stock price of Apple?",
            answer="I don't know based on the provided documents.",
            context_relevance=0.20,
            faithfulness=1.0,
            citation_accuracy=1.0,
            total_citations=0,
        )
        self.assertEqual(grade, "CORRECT_REFUSAL")

    def test_answer_grade_incorrect_refusal(self):
        grade = self.evaluator.assign_answer_grade(
            question="What vector database does the platform use?",
            answer="I don't know based on the provided documents.",
            context_relevance=0.85,  # Context clearly had it!
            faithfulness=1.0,
            citation_accuracy=1.0,
            total_citations=0,
        )
        self.assertEqual(grade, "INCORRECT_REFUSAL")

    def test_answer_grade_incorrect_hallucination(self):
        grade = self.evaluator.assign_answer_grade(
            question="What database is used?",
            answer="The system runs entirely on Neo4j graph clusters.",
            context_relevance=0.6,
            faithfulness=0.1,  # Low faithfulness
            citation_accuracy=0.0,
            total_citations=0,
        )
        self.assertEqual(grade, "INCORRECT")

    def test_results_csv_row_schema_matches_readme(self):
        result = EvaluationResult(
            request_id="req_test_123",
            question="Test question?",
            answer="Test answer [1].",
            first_token_ms=120.5,
            total_ms=450.2,
            tokens_in=300,
            tokens_out=100,
            retrieval_setting="Balanced",
            answer_grade="CORRECT_AND_CITED",
            status="SUCCESS",
            retries=0,
        )
        row = result.to_csv_row(scenario="Steady Load", source="unit_test")
        expected_keys = [
            "request_id",
            "scenario",
            "source",
            "start_time",
            "first_token_ms",
            "total_ms",
            "status",
            "retries",
            "tokens_in",
            "tokens_out",
            "retrieval_setting",
            "answer_grade",
        ]
        self.assertEqual(list(row.keys()), expected_keys)
        self.assertEqual(row["request_id"], "req_test_123")
        self.assertEqual(row["answer_grade"], "CORRECT_AND_CITED")


if __name__ == "__main__":
    unittest.main()
