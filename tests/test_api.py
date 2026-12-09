"""
tests/test_api.py
-------------------
FastAPI route/integration tests using the TestClient. Covers request/response
contracts, ERP domain metadata endpoints, file upload validation, and chat guardrails.
"""

import io
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app


class TestCoreAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config["TESTING"] = True

    def setUp(self):
        self.client = self.app.test_client()
        self.client.post("/login", data={"username": "demo", "password": "demo123"})

    def test_home_page_loads(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Enterprise ERP Business Domains", resp.text)
        # Verify removed UI sections are absent and streamlined controls are present
        for removed_id in ("view-reliability", "view-guardrails", "view-agent", "view-documents"):
            self.assertNotIn(removed_id, resp.text)
        for active_id in ("view-dashboard", "view-chat", "view-eval", "view-upload", "view-usage", "docSearchInput", "chatPresetSelect"):
            self.assertIn(active_id, resp.text)

    def test_home_page_redirects_when_not_logged_in(self):
        anon_client = self.app.test_client()
        resp = anon_client.get("/", follow_redirects=False)
        self.assertIn(resp.status_code, (301, 302, 303, 307))

    def test_health_endpoint(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        self.assertEqual(body["data"]["status"], "ok")

    def test_erp_domains_endpoint(self):
        resp = self.client.get("/api/erp/domains")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        domains = body["data"]
        self.assertEqual(len(domains), 7)
        for key in ("finance", "hr", "supply_chain", "operations", "sales", "legal", "general"):
            self.assertIn(key, domains)

    def test_stats_endpoint_shape(self):
        resp = self.client.get("/api/stats")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        for key in ("total_documents", "total_pages", "total_chunks", "erp_domain_breakdown", "erp_domains"):
            self.assertIn(key, body["data"])

    def test_usage_endpoint_shape(self):
        resp = self.client.get("/api/usage")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertIn("estimated_cost_usd", body["data"])

    def test_upload_with_no_files_returns_400(self):
        resp = self.client.post("/api/upload", data={})
        self.assertEqual(resp.status_code, 400)
        self.assertFalse(resp.get_json()["success"])

    def test_upload_rejects_unsupported_extension(self):
        resp = self.client.post(
            "/api/upload",
            files=[("files", ("malware.exe", io.BytesIO(b"not a real file"), "application/octet-stream"))],
        )
        body = resp.get_json()
        self.assertFalse(body["data"][0]["success"])

    def test_upload_txt_file_with_erp_classification_succeeds(self):
        content = b"Q3 2026 Financial Report: Total Revenue grew 18% to $42.5M with 22% EBITDA margin."
        resp = self.client.post(
            "/api/upload",
            files=[("files", ("Q3_Financial_Summary.txt", io.BytesIO(content), "text/plain"))],
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["data"][0]["success"])
        doc = body["data"][0]["document"]
        self.assertGreaterEqual(doc["total_chunks"], 1)
        self.assertEqual(doc["erp_domain"], "finance")
        # Clean up uploaded doc
        self.client.delete(f"/api/documents/{doc['doc_id']}")

    def test_chat_ask_without_question_returns_400(self):
        resp = self.client.post("/api/chat/ask", json={"question": ""})
        self.assertEqual(resp.status_code, 400)

    def test_openrouter_provider_fallback_chain(self):
        from unittest.mock import patch, MagicMock
        from services.llm_provider import OpenRouterProvider

        prov = OpenRouterProvider(
            api_key="sk-or-test-key",
            model_name="broken/primary-model",
            fallback_models=["nvidia/nemotron-3.5-lightning:free"],
        )

        fail_resp = MagicMock(status_code=429, text="rate limited")
        ok_resp = MagicMock(
            status_code=200,
            json=lambda: {
                "model": "nvidia/nemotron-3.5-lightning:free",
                "choices": [{"message": {"content": "Verified financial answer [1]."}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 8},
            },
        )
        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.post.side_effect = [fail_resp, ok_resp]

        with patch("services.llm_provider._is_openrouter_reachable", return_value=True), patch(
            "httpx.Client", return_value=mock_client
        ):
            res = prov.generate_answer("What is EBITDA?", "", "EBITDA is $5M.", "[1]")
            self.assertEqual(res["answer"], "Verified financial answer [1].")
            self.assertIn("nvidia/nemotron-3.5-lightning:free", res["provider"])


if __name__ == "__main__":
    unittest.main()
