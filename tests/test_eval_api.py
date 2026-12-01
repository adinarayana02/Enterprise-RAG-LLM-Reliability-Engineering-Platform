"""
tests/test_eval_api.py
----------------------
API integration tests for RAG Evaluation and Reliability endpoints:
  - /api/eval/stats
  - /api/eval/recent
  - /api/eval/configs (retrieval preset switching)
  - /api/eval/benchmark/run
  - /api/eval/benchmark/status
  - /api/eval/benchmark/export
  - /api/reliability/stats
  - /api/reliability/circuit-breaker/reset
  - /api/reliability/standin/config
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from app import create_app
    HAS_FLASK = True
except ImportError:
    HAS_FLASK = False
    create_app = None

from services.standin_provider import standin_provider
from services.reliability_service import reliability_pipeline
from services.llm_provider import set_active_provider


@unittest.skipUnless(HAS_FLASK, "Flask is not installed in the current environment")
class TestEvalReliabilityAPI(unittest.TestCase):

    def setUp(self):
        self.app = create_app()
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

        # Login as demo user
        self.client.post("/login", data={"username": "demo", "password": "demo123"})
        standin_provider.base_latency_ms = 10.0
        standin_provider.failure_rate = 0.0
        reliability_pipeline.circuit_breaker.reset()
        set_active_provider("standin")

    def test_eval_stats_endpoint(self):
        resp = self.client.get("/api/eval/stats")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        self.assertIn("metrics", body["data"])
        self.assertIn("avg_faithfulness", body["data"]["metrics"])
        self.assertIn("active_retrieval_config", body["data"])

    def test_eval_recent_endpoint(self):
        resp = self.client.get("/api/eval/recent")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        self.assertIsInstance(body["data"], list)

    def test_eval_configs_get_and_post(self):
        # GET configs
        resp = self.client.get("/api/eval/configs")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        self.assertIn("available", body["data"])

        # POST switch to baseline
        resp = self.client.post("/api/eval/configs", json={"preset": "baseline"})
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["data"]["name"], "Baseline")

        # POST switch back to balanced
        resp = self.client.post("/api/eval/configs", json={"preset": "balanced"})
        self.assertEqual(resp.status_code, 200)

    def test_reliability_stats_endpoint(self):
        resp = self.client.get("/api/reliability/stats")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        self.assertIn("telemetry", body["data"])
        self.assertIn("circuit_state", body["data"]["telemetry"])
        self.assertIn("active_concurrency", body["data"]["telemetry"])

    def test_circuit_breaker_reset_endpoint(self):
        resp = self.client.post("/api/reliability/circuit-breaker/reset")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])

    def test_standin_config_update(self):
        resp = self.client.post("/api/reliability/standin/config", json={
            "base_latency_ms": 250,
            "failure_rate": 0.05,
            "simulate_rate_limit": False,
        })
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        self.assertEqual(body["data"]["base_latency_ms"], 250)

    def test_benchmark_run_and_status(self):
        # Run synchronous small test
        resp = self.client.post("/api/eval/benchmark/run", json={
            "scenario": "Steady Load",
            "retrieval_setting": "Balanced",
            "request_count": 2,
            "async": False,
        })
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        self.assertEqual(body["data"]["total_requests"], 2)

        # Poll status
        resp = self.client.get("/api/eval/benchmark/status")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])

    def test_benchmark_export_csv(self):
        resp = self.client.get("/api/eval/benchmark/export")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/csv", resp.headers.get("content-type", ""))


if __name__ == "__main__":
    unittest.main()
