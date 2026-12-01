"""
tests/test_standin_provider.py
------------------------------
Unit tests for the Stand-in Simulation Provider:
  - Grounded answer generation and [n] citation insertion
  - Refusal behavior when context is absent
  - Latency simulation
  - Simulated 429 rate limit errors
  - Simulated daily budget exhaustion
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.standin_provider import (
    StandInProvider,
    StandInRateLimitError,
    StandInQuotaExhaustedError,
)


class TestStandInProvider(unittest.TestCase):

    def setUp(self):
        self.provider = StandInProvider(base_latency_ms=20.0, failure_rate=0.0)

    def test_standin_grounded_generation_with_citations(self):
        context = "[1] The Relay is an enterprise RAG platform.\n\n[2] It provides reliability engineering."
        res = self.provider.generate(
            question="What is The Relay?",
            history="",
            context=context,
        )
        self.assertIn("answer", res)
        self.assertTrue(len(res["answer"]) > 10)
        self.assertIn("[1]", res["answer"])
        self.assertEqual(res["provider"], "Stand-in Provider (Simulation)")
        self.assertGreater(res["input_tokens"], 0)
        self.assertGreater(res["output_tokens"], 0)

    def test_standin_refusal_when_context_empty(self):
        res = self.provider.generate(
            question="What is quantum gravity?",
            history="",
            context="",
        )
        self.assertEqual(res["answer"], "I don't know based on the provided documents.")

    def test_standin_rate_limit_simulation(self):
        self.provider.simulate_rate_limit = True
        # Provider will trip on request count % 4 == 0
        tripped = False
        try:
            for _ in range(5):
                self.provider.generate("Test question", context="[1] Some context.")
        except StandInRateLimitError:
            tripped = True
        self.assertTrue(tripped)

    def test_standin_daily_quota_exhaustion_simulation(self):
        # Set a tiny daily budget
        self.provider.daily_token_budget = 50
        with self.assertRaises(StandInQuotaExhaustedError):
            for _ in range(5):
                self.provider.generate("Test question", context="[1] A lot of context words to exhaust budget.")

    def test_standin_summarize(self):
        doc = "Enterprise RAG platforms optimize retrieval. They evaluate hallucinations with automated metrics. Reliable AI requires bounded queues."
        summary = self.provider.summarize(doc)
        self.assertIn("This document covers:", summary)

    def test_standin_suggest_questions(self):
        doc = "The architecture features sentence-transformers, ChromaDB, and rate limiting controllers."
        questions = self.provider.suggest_questions(doc, n=3)
        self.assertEqual(len(questions), 3)
        self.assertTrue(all("?" in q for q in questions))


if __name__ == "__main__":
    unittest.main()
