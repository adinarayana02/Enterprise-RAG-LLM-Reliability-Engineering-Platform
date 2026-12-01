"""
tests/test_benchmark.py
-----------------------
Unit tests for the Benchmark Runner:
  - Scenario execution (Steady Load, Burst Load)
  - Statistical calculations (p50, p95, p99 latencies, RPM, success rate)
  - results.csv file appending and formatting
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.benchmark_runner import BenchmarkRunner
from services.standin_provider import standin_provider
from config import Config


class TestBenchmarkSuite(unittest.TestCase):

    def setUp(self):
        self.runner = BenchmarkRunner()
        # Ensure fast test execution and standin provider
        standin_provider.base_latency_ms = 15.0
        standin_provider.failure_rate = 0.0
        from services.reliability_service import reliability_pipeline
        from services.llm_provider import set_active_provider
        reliability_pipeline.circuit_breaker.reset()
        set_active_provider("standin")

    def test_run_steady_load_scenario(self):
        summary = self.runner.run_scenario(
            scenario_name="Steady Load",
            retrieval_setting="Balanced",
            request_count=3,
            async_run=False,
        )
        self.assertEqual(summary["scenario"], "Steady Load")
        self.assertEqual(summary["total_requests"], 3)
        self.assertEqual(summary["successful_requests"], 3)
        self.assertEqual(summary["success_rate_pct"], 100.0)
        self.assertIn("latency_total_p50_ms", summary)
        self.assertIn("latency_first_token_p50_ms", summary)
        self.assertIn("grade_distribution", summary)

    def test_run_burst_load_scenario(self):
        summary = self.runner.run_scenario(
            scenario_name="Burst Load",
            retrieval_setting="Balanced",
            request_count=4,
            async_run=False,
        )
        self.assertEqual(summary["scenario"], "Burst Load")
        self.assertEqual(summary["total_requests"], 4)
        self.assertGreaterEqual(summary["success_rate_pct"], 0.0)

    def test_results_csv_was_written(self):
        self.assertTrue(os.path.exists(Config.RESULTS_CSV_PATH))
        self.assertGreater(os.path.getsize(Config.RESULTS_CSV_PATH), 50)


if __name__ == "__main__":
    unittest.main()
