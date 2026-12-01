"""
tests/test_database_security.py
---------------------------------
Comprehensive unit and integration tests verifying:
  1. Relational database schema & persistence (SQLite + SQLAlchemy)
  2. PBKDF2 credential hashing & authentication
  3. Multi-tenant document isolation and privacy protection
  4. File sizing limits and storage quota enforcement
  5. Vector store tenant isolation
"""

import unittest
import os
import io
import uuid

from database.db import get_db_session, init_db
from database.models import UserModel, DocumentModel, format_bytes
from services.auth_service import register_user, verify_credentials, get_user, update_user_file_settings, AuthError
from services import document_registry
from services.rag_pipeline import ingest_file, answer_question, delete_document_everywhere, PipelineError
from services.vector_store import add_chunks, similarity_search
from models.document import Chunk, Document


class TestDatabaseSecurityAndPrivacy(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        init_db()
        cls.run_id = uuid.uuid4().hex[:6]
        cls.created_users = []
        cls.created_docs = []

    @classmethod
    def tearDownClass(cls):
        with get_db_session() as session:
            for did in cls.created_docs:
                session.query(DocumentModel).filter_by(doc_id=did).delete()
            for uname in cls.created_users:
                session.query(UserModel).filter_by(username=uname).delete()

    def test_01_user_credential_storage_and_hashing(self):
        """Verify user credentials are stored with salted PBKDF2 hashes in SQLite."""
        uname = f"secuser_{self.run_id}"
        self.created_users.append(uname)
        pwd = "SecretPassword123!"
        
        user = register_user(username=uname, password=pwd, display_name="Security User")
        self.assertIsNotNone(user.id)
        self.assertEqual(user.username, uname)
        self.assertEqual(user.display_name, "Security User")

        # Verify password is NOT stored in plain text
        with get_db_session() as session:
            db_user = session.query(UserModel).filter_by(username=uname).first()
            self.assertIsNotNone(db_user)
            self.assertNotEqual(db_user.password_hash, pwd)
            self.assertTrue(db_user.password_hash.startswith("scrypt:") or db_user.password_hash.startswith("pbkdf2:"))
            self.assertTrue(db_user.check_password(pwd))
            self.assertFalse(db_user.check_password("WrongPassword"))

        # Verify verification service
        verified = verify_credentials(uname, pwd)
        self.assertEqual(verified.username, uname)

        with self.assertRaises(AuthError):
            verify_credentials(uname, "WrongPassword")

    def test_02_duplicate_user_rejection(self):
        """Verify unique constraint on usernames prevents duplicate account spoofing."""
        with self.assertRaises(AuthError):
            register_user(username="admin", password="password123")

    def test_03_file_sizing_and_quota_bounds(self):
        """Verify per-user file sizing limits and quota calculations."""
        uname = f"quotauser_{self.run_id}"
        self.created_users.append(uname)
        register_user(username=uname, password="QuotaPass123", display_name="Quota User")
        
        quota_info = document_registry.get_user_quota_info(uname)
        self.assertEqual(quota_info["quota_mb"], 100)
        self.assertEqual(quota_info["max_file_size_mb"], 25)
        self.assertEqual(quota_info["used_bytes"], 0)

        # Update personal file size limit
        updated = update_user_file_settings(uname, max_file_size_mb=40)
        self.assertEqual(updated.max_file_size_mb, 40)

        # Ensure user limit cannot exceed system cap (50MB for standard user)
        capped = update_user_file_settings(uname, max_file_size_mb=500)
        self.assertEqual(capped.max_file_size_mb, 50)

    def test_04_multi_tenant_document_isolation(self):
        """Verify documents belonging to User A are never visible to User B."""
        u_a = f"tenant_a_{self.run_id}"
        u_b = f"tenant_b_{self.run_id}"
        doc_id = f"doc_tenant_a_{self.run_id}"
        self.created_users.extend([u_a, u_b])
        self.created_docs.append(doc_id)

        user_a = register_user(username=u_a, password="PasswordA123", display_name="Tenant A")
        register_user(username=u_b, password="PasswordB123", display_name="Tenant B")

        # Create document owned by Tenant A
        doc_a = Document(
            doc_id=doc_id,
            user_id=user_a.id,
            owner_username=u_a,
            original_name="Confidential_A.pdf",
            stored_path="test_a.pdf",
            extension="pdf",
            size_bytes=1024 * 50,  # 50 KB
            status="processed",
            total_pages=2,
            total_chunks=3,
        )
        document_registry.register(doc_a)

        # Verify Tenant A sees their document
        docs_a = document_registry.list_for_user(u_a, is_admin=False)
        self.assertTrue(any(d.doc_id == doc_id for d in docs_a))

        # Verify Tenant B CANNOT see Tenant A's document
        docs_b = document_registry.list_for_user(u_b, is_admin=False)
        self.assertFalse(any(d.doc_id == doc_id for d in docs_b))

        # Verify Admin CAN see all documents
        admin_docs = document_registry.list_for_user("admin", is_admin=True)
        self.assertTrue(any(d.doc_id == doc_id for d in admin_docs))

        # Verify Tenant B cannot delete Tenant A's document
        with self.assertRaises(PipelineError):
            delete_document_everywhere(doc_id, username=u_b, is_admin=False)

    def test_05_vector_search_tenant_privacy(self):
        """Verify vector search returns only chunks belonging to the querying user."""
        chunk_a = Chunk(
            chunk_id="chunk_priv_a_1",
            doc_id="doc_a_1",
            document_name="doc_a.pdf",
            page_number=1,
            text="The top secret revenue formula for company A is alpha 42.",
            chunk_index=0,
            user_id=101,
            owner_username="company_a",
        )
        chunk_b = Chunk(
            chunk_id="chunk_priv_b_1",
            doc_id="doc_b_1",
            document_name="doc_b.pdf",
            page_number=1,
            text="The internal operations plan for company B is beta 99.",
            chunk_index=0,
            user_id=102,
            owner_username="company_b",
        )
        add_chunks([chunk_a, chunk_b])

        # Company B searches for revenue formula
        res_b = similarity_search("revenue formula", top_k=5, user_filter="company_b", is_admin=False)
        # Must NOT return Company A's chunk
        for match in res_b:
            self.assertNotEqual(match.get("metadata", {}).get("owner_username"), "company_a")

        # Company A searches
        res_a = similarity_search("revenue formula", top_k=5, user_filter="company_a", is_admin=False)
        self.assertTrue(all(m.get("metadata", {}).get("owner_username") in ("company_a", "system") for m in res_a))

    def test_06_format_bytes_utility(self):
        """Verify human-readable byte formatting across all order of magnitudes."""
        self.assertEqual(format_bytes(500), "500 B")
        self.assertEqual(format_bytes(1024), "1.0 KB")
        self.assertEqual(format_bytes(1024 * 1024 * 5), "5.0 MB")
        self.assertEqual(format_bytes(1024 * 1024 * 1024 * 2), "2.00 GB")


if __name__ == "__main__":
    unittest.main()
