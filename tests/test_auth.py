"""
tests/test_auth.py
---------------------
Tests for FastAPI login/logout/registration system and route protection
(login_required + multi-tenant session isolation).
"""

import unittest
import uuid
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app
from database.db import get_db_session
from database.models import UserModel


class TestAuthRoutes(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.run_id = uuid.uuid4().hex[:6]
        cls.created_users = []

    @classmethod
    def tearDownClass(cls):
        with get_db_session() as session:
            for uname in cls.created_users:
                session.query(UserModel).filter_by(username=uname).delete()

    def setUp(self):
        self.client = self.app.test_client()

    def test_root_redirects_to_login_when_unauthenticated(self):
        resp = self.client.get("/", follow_redirects=False)
        self.assertIn(resp.status_code, (301, 302, 303, 307))
        self.assertIn("/login", resp.headers.get("location", ""))

    def test_protected_api_returns_401_json_when_unauthenticated(self):
        resp = self.client.get("/api/stats")
        self.assertEqual(resp.status_code, 401)
        self.assertFalse(resp.get_json()["success"])

    def test_health_endpoint_is_public(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["data"]["status"], "ok")

    def test_login_with_demo_credentials_succeeds(self):
        resp = self.client.post(
            "/login",
            data={"username": "demo", "password": "demo123"},
            follow_redirects=False,
        )
        self.assertIn(resp.status_code, (301, 302, 303))
        # Authenticated request succeeds
        stats_resp = self.client.get("/api/stats")
        self.assertEqual(stats_resp.status_code, 200)

    def test_login_with_bad_credentials_fails(self):
        resp = self.client.post("/login", data={"username": "demo", "password": "wrongpass"})
        self.assertEqual(resp.status_code, 401)
        self.assertIn("Invalid username or password", resp.text)

    def test_authenticated_user_can_access_dashboard(self):
        self.client.post("/login", data={"username": "admin", "password": "admin123"})
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("THE RELAY", resp.text)

    def test_logout_clears_session(self):
        self.client.post("/login", data={"username": "demo", "password": "demo123"})
        self.client.get("/logout", follow_redirects=False)
        resp = self.client.get("/api/stats")
        self.assertEqual(resp.status_code, 401)

    def test_register_new_user_and_auto_login(self):
        uname = f"newuser_{self.run_id}"
        self.created_users.append(uname)
        resp = self.client.post(
            "/register",
            data={"username": uname, "password": "securepass123", "display_name": "New User"},
            follow_redirects=False,
        )
        self.assertIn(resp.status_code, (301, 302, 303))
        stats_resp = self.client.get("/api/stats")
        self.assertEqual(stats_resp.status_code, 200)

    def test_register_duplicate_username_fails(self):
        uname = f"dupeuser_{self.run_id}"
        self.created_users.append(uname)
        self.client.post("/register", data={"username": uname, "password": "securepass123"})
        self.client.get("/logout", follow_redirects=False)
        resp = self.client.post("/register", data={"username": uname, "password": "anotherpass"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("already", resp.text.lower())


if __name__ == "__main__":
    unittest.main()
