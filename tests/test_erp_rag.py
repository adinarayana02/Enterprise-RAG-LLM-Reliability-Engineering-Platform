"""
tests/test_erp_rag.py
---------------------
Tests for Enterprise ERP RAG across all 7 corporate domains:
  - Finance & Accounting
  - Human Resources & Talent
  - Supply Chain & Procurement
  - Operations & Manufacturing
  - Sales, CRM & Contracts
  - Legal, Risk & Regulatory Compliance
  - Corporate & Executive Strategy
Covers domain classification, fiscal extraction, RAG synthesis prompts, and
vector metadata filtering.
"""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.erp_service import (
    ERP_DOMAINS,
    classify_document_erp_domain,
    classify_query_erp_domain,
    get_domain_rag_instructions,
    get_erp_metadata_summary,
)
from services.text_splitter import split_pages_into_chunks
from services import vector_store
from config import Config


class TestErpRagSystem(unittest.TestCase):

    def test_all_seven_erp_domains_registered(self):
        expected = {
            "finance",
            "hr",
            "supply_chain",
            "operations",
            "sales",
            "legal",
            "general",
        }
        self.assertEqual(set(ERP_DOMAINS.keys()), expected)
        summary = get_erp_metadata_summary()
        self.assertEqual(len(summary), 7)

    def test_document_classification_and_fiscal_period(self):
        dom, dtype, fiscal = classify_document_erp_domain(
            "Q3_2025_Financial_Statement.pdf",
            "Consolidated balance sheet, EBITDA operating margin, and accounts payable ledger for Q3 FY2025.",
        )
        self.assertEqual(dom, "finance")
        self.assertTrue("Q3" in fiscal or "2025" in fiscal)

        dom_hr, dtype_hr, _ = classify_document_erp_domain(
            "Employee_Handbook_2026.docx",
            "Paid time off, parental leave policy, payroll deductions, and employee onboarding.",
        )
        self.assertEqual(dom_hr, "hr")

        dom_scm, _, _ = classify_document_erp_domain(
            "Vendor_Supplier_Procurement_Contract.pdf",
            "Purchase order SLA, bill of materials, warehouse inventory lead times, and freight terms.",
        )
        self.assertEqual(dom_scm, "supply_chain")

        dom_ops, _, _ = classify_document_erp_domain(
            "ISO_9001_Plant_Maintenance_SOP.docx",
            "Standard operating procedure for assembly line quality assurance inspection and equipment calibration.",
        )
        self.assertEqual(dom_ops, "operations")

        dom_legal, _, _ = classify_document_erp_domain(
            "SOC2_GDPR_Compliance_Audit.pdf",
            "Regulatory compliance audit covering GDPR data privacy, HIPAA safeguards, and mutual NDA.",
        )
        self.assertEqual(dom_legal, "legal")

    def test_explicit_domain_override(self):
        dom, dtype, _ = classify_document_erp_domain(
            "misc_notes.txt",
            "Unstructured notes",
            explicit_domain="sales",
        )
        self.assertEqual(dom, "sales")

    def test_query_domain_routing(self):
        self.assertEqual(classify_query_erp_domain("What is the Q3 EBITDA operating margin and tax variance?"), "finance")
        self.assertEqual(classify_query_erp_domain("How many days of parental leave and PTO are offered?"), "hr")
        self.assertEqual(classify_query_erp_domain("What are our GDPR and SOC 2 compliance audit rules?"), "legal")

    def test_domain_specific_rag_instructions(self):
        fin_prompt = get_domain_rag_instructions("finance")
        self.assertIn("FINANCE", fin_prompt.upper())
        hr_prompt = get_domain_rag_instructions("hr")
        self.assertIn("HR", hr_prompt.upper())
        self.assertIn("CORPORATE KNOWLEDGE BASE", get_domain_rag_instructions("unknown_domain").upper())

    def test_chunk_metadata_and_vector_domain_isolation(self):
        orig_dir = Config.CHROMA_PERSIST_DIR
        orig_col = Config.COLLECTION_NAME
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            Config.CHROMA_PERSIST_DIR = tmpdir
            Config.COLLECTION_NAME = "test_erp_col"
            vector_store._client = None
            vector_store._collection = None
            try:
                fin_chunks = split_pages_into_chunks(
                    [("Q3 EBITDA was $12.4 million with 19% operating margin.", 1)],
                    doc_id="fin_1",
                    document_name="q3_fin.pdf",
                    user_id=1,
                    owner_username="erp_tester",
                    company_name="Acme Global Inc.",
                    erp_domain="finance",
                    doc_type="Financial Statement",
                    fiscal_period="Q3 FY2025",
                )
                hr_chunks = split_pages_into_chunks(
                    [("Employees receive 20 days of annual paid time off and parental leave.", 1)],
                    doc_id="hr_1",
                    document_name="hr_policy.docx",
                    user_id=1,
                    owner_username="erp_tester",
                    company_name="Acme Global Inc.",
                    erp_domain="hr",
                    doc_type="HR Policy",
                    fiscal_period="FY2026",
                )
                vector_store.add_chunks(fin_chunks + hr_chunks)

                fin_hits = vector_store.similarity_search(
                    "annual policy", top_k=5, user_filter="erp_tester", erp_domain="finance"
                )
                self.assertTrue(len(fin_hits) >= 1)
                self.assertTrue(all(h["metadata"].get("erp_domain") == "finance" for h in fin_hits))
            finally:
                Config.CHROMA_PERSIST_DIR = orig_dir
                Config.COLLECTION_NAME = orig_col
                vector_store._client = None
                vector_store._collection = None
                import gc
                gc.collect()


if __name__ == "__main__":
    unittest.main()
