"""
services/erp_service.py
-----------------------
Enterprise Resource Planning (ERP) Domain Intelligence Engine for The Relay.

Provides specialized multi-domain capabilities across all enterprise operations:
  1. Finance & Accounting (F&A)
  2. Human Resources & Talent (HRMS / HCM)
  3. Supply Chain, Procurement & Logistics (SCM)
  4. Operations, Quality Assurance & Manufacturing
  5. Sales, CRM & Customer Contracts
  6. Legal, Risk & Regulatory Compliance (GRC)
  7. Corporate & General Management

Key functionalities:
  - Document domain auto-classification & document type taxonomy
  - Fiscal period extraction (FY2026, Q3, 2025-2026)
  - Query domain intent classification
  - Domain-specific prompt engineering and validation guardrails
  - Cross-domain ERP analytics and knowledge statistics
"""

import re
from typing import Dict, Any, Tuple, Optional, List
from utils.logger import get_logger

logger = get_logger(__name__)

# Complete ERP Domain Registry
ERP_DOMAINS: Dict[str, Dict[str, Any]] = {
    "finance": {
        "id": "finance",
        "name": "Finance & Accounting",
        "short_name": "Finance",
        "code": "FIN",
        "icon": "fa-coins",
        "color": "#10b981", # Emerald
        "badge_class": "badge-finance",
        "description": "General Ledger, Invoices, Purchase Orders, Balance Sheets, Tax Filings, EBITDA, Budget Auditing",
        "doc_types": ["Invoice", "Purchase Order", "Tax Return", "Balance Sheet", "Expense Report", "Budget Audit", "Financial Statement"],
    },
    "hr": {
        "id": "hr",
        "name": "Human Resources & Talent",
        "short_name": "HR",
        "code": "HRM",
        "icon": "fa-users",
        "color": "#3b82f6", # Blue
        "badge_class": "badge-hr",
        "description": "Employee Handbooks, Payroll Policies, Health Benefits, Performance Reviews, Onboarding SOPs, NDAs",
        "doc_types": ["Employee Handbook", "HR Policy", "Offer Letter / Contract", "Benefits Guide", "Performance Review", "Severance Policy"],
    },
    "supply_chain": {
        "id": "supply_chain",
        "name": "Supply Chain & Procurement",
        "short_name": "Supply Chain",
        "code": "SCM",
        "icon": "fa-truck-loading",
        "color": "#f59e0b", # Amber
        "badge_class": "badge-scm",
        "description": "Vendor Agreements, RFP / RFQ Bids, Bill of Materials (BOM), Inventory Logs, Shipping & Freight SOPs",
        "doc_types": ["Vendor Agreement", "RFP / Bid Document", "Bill of Materials (BOM)", "Inventory Report", "Supplier SLA", "Logistics Guide"],
    },
    "operations": {
        "id": "operations",
        "name": "Operations & Manufacturing",
        "short_name": "Operations",
        "code": "OPS",
        "icon": "fa-industry",
        "color": "#8b5cf6", # Purple
        "badge_class": "badge-ops",
        "description": "Standard Operating Procedures (SOPs), QA Guidelines, ISO Standards, Machine Manuals, Safety Protocols",
        "doc_types": ["Standard Operating Procedure (SOP)", "Quality Manual (QA)", "ISO Standard", "Safety Protocol", "Maintenance Guide"],
    },
    "sales": {
        "id": "sales",
        "name": "Sales, CRM & Contracts",
        "short_name": "Sales & CRM",
        "code": "CRM",
        "icon": "fa-handshake",
        "color": "#ec4899", # Pink
        "badge_class": "badge-sales",
        "description": "Master Services Agreements (MSA), Statements of Work (SOW), Pricing Rate Cards, Customer SLAs",
        "doc_types": ["Master Services Agreement (MSA)", "Statement of Work (SOW)", "Pricing Rate Card", "Customer Contract", "Sales Proposal"],
    },
    "legal": {
        "id": "legal",
        "name": "Legal, Risk & Compliance",
        "short_name": "Legal & Risk",
        "code": "GRC",
        "icon": "fa-balance-scale",
        "color": "#ef4444", # Red
        "badge_class": "badge-legal",
        "description": "Regulatory Compliance (SOC 2, ISO 27001, GDPR, HIPAA), Audit Reports, Risk Assessments, Governing Law",
        "doc_types": ["Compliance Certificate", "Audit Report", "Non-Disclosure Agreement (NDA)", "Risk Assessment", "Privacy Policy"],
    },
    "general": {
        "id": "general",
        "name": "Corporate & General",
        "short_name": "General",
        "code": "CORP",
        "icon": "fa-building",
        "color": "#6b7280", # Slate Gray
        "badge_class": "badge-general",
        "description": "Executive Briefings, Board Minutes, Cross-Departmental Strategy, Corporate Communications",
        "doc_types": ["Executive Briefing", "Board Meeting Minutes", "Corporate Strategy", "General Memo"],
    },
}

# Domain keyword pattern maps for automated classification
_DOMAIN_PATTERNS = {
    "finance": [
        r"\binvoice\b", r"\bpurchase\s+order\b", r"\bpo\b", r"\bbalance\s+sheet\b",
        r"\btax\b", r"\baudit\b", r"\bledger\b", r"\bexpense\b", r"\bebitda\b",
        r"\brevenue\b", r"\bnet\s+income\b", r"\bcash\s+flow\b", r"\baccounts\s+payable\b",
        r"\baccounts\s+receivable\b", r"\bpayroll\s+audit\b", r"\bfiscal\s+year\b",
        r"\bcost\s+center\b", r"\bdepreciation\b", r"\bdebit\b", r"\bcredit\s+memo\b"
    ],
    "hr": [
        r"\bemployee\b", r"\bhandbook\b", r"\bhuman\s+resources\b", r"\bbenefits\b",
        r"\bleave\s+policy\b", r"\bvacation\b", r"\bpto\b", r"\bpaid\s+time\s+off\b",
        r"\bsick\s+leave\b", r"\bparental\s+leave\b", r"\bmaternity\b", r"\bpaternity\b",
        r"\bcompensation\b", r"\bonboarding\b", r"\bperformance\s+review\b",
        r"\bseverance\b", r"\bcode\s+of\s+conduct\b", r"\bworkplace\b", r"\btermination\b",
        r"\btraining\b", r"\btalent\b", r"\bhiring\b", r"\bpayroll\b", r"\bposh\b"
    ],
    "supply_chain": [
        r"\bvendor\b", r"\bsupplier\b", r"\bprocurement\b", r"\brfp\b", r"\brfq\b",
        r"\bbill\s+of\s+materials\b", r"\bbom\b", r"\binventory\b", r"\blogistics\b",
        r"\bfreight\b", r"\bshipping\b", r"\bwarehouse\b", r"\bsupply\s+chain\b",
        r"\blead\s+time\b", r"\bdistribution\b", r"\bfulfillment\b", r"\bpurchase\s+requisition\b"
    ],
    "operations": [
        r"\bsop\b", r"\bstandard\s+operating\s+procedure\b", r"\bmanufacturing\b",
        r"\bquality\s+assurance\b", r"\bqa\b", r"\bqc\b", r"\biso\s*\d+\b",
        r"\bequipment\b", r"\bmaintenance\b", r"\bfacility\b", r"\bsafety\s+protocol\b",
        r"\bincident\s+report\b", r"\bcalibration\b", r"\bplant\b", r"\bworkflow\b"
    ],
    "sales": [
        r"\bmsa\b", r"\bmaster\s+services\s+agreement\b", r"\bsow\b", r"\bstatement\s+of\s+work\b",
        r"\brate\s+card\b", r"\bpricing\b", r"\bcustomer\b", r"\bclient\b",
        r"\bsales\b", r"\bcrm\b", r"\bproposal\b", r"\bcontract\s+value\b",
        r"\bdeliverable\b", r"\brenewal\b", r"\bsubscription\b"
    ],
    "legal": [
        r"\bcompliance\b", r"\bregulatory\b", r"\bgdpr\b", r"\bhipaa\b", r"\bsoc\s*2\b",
        r"\bindemnification\b", r"\bliability\b", r"\bjurisdiction\b", r"\bgoverning\s+law\b",
        r"\bnda\b", r"\bnon-disclosure\b", r"\bconfidentiality\s+agreement\b",
        r"\brisk\s+management\b", r"\blitigation\b", r"\bip\s+assignment\b"
    ],
}


def extract_fiscal_period(text: str) -> Optional[str]:
    """Extract fiscal period references such as FY2026, Q3-2025, or 2025-2026."""
    patterns = [
        r"\bFY\s*20\d{2}\b",
        r"\bQ[1-4]\s*[-/]?\s*20\d{2}\b",
        r"\b20\d{2}\s*[-/]\s*20\d{2}\b",
        r"\bFiscal\s+Year\s+20\d{2}\b",
        r"\bFirst\s+Quarter\s+20\d{2}\b",
    ]
    for pat in patterns:
        match = re.search(pat, text, re.IGNORECASE)
        if match:
            return match.group(0).upper().replace(" ", "")
    return None


def classify_document_erp_domain(
    filename: str,
    sample_text: str = "",
    explicit_domain: Optional[str] = None
) -> Tuple[str, str, Optional[str]]:
    """
    Intelligently classifies an uploaded document into an ERP Domain, Doc Type, and Fiscal Period.
    Returns:
        (erp_domain, doc_type, fiscal_period)
    """
    if explicit_domain and explicit_domain.lower() in ERP_DOMAINS:
        domain = explicit_domain.lower()
        doc_type = ERP_DOMAINS[domain]["doc_types"][0]
        period = extract_fiscal_period(filename + " " + sample_text[:1000])
        return domain, doc_type, period

    combined = (filename + " " + sample_text[:4000]).lower()
    scores: Dict[str, int] = {k: 0 for k in ERP_DOMAINS.keys() if k != "general"}

    # Filename match (weighted 3x)
    fn_lower = filename.lower()
    for domain, patterns in _DOMAIN_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, fn_lower):
                scores[domain] += 3

    # Sample text match
    for domain, patterns in _DOMAIN_PATTERNS.items():
        for pat in patterns:
            hits = len(re.findall(pat, combined))
            scores[domain] += min(hits, 5)

    best_domain = max(scores, key=scores.get)
    if scores[best_domain] > 0:
        domain_choice = best_domain
    else:
        domain_choice = "general"

    # Determine Doc Type
    doc_types = ERP_DOMAINS[domain_choice]["doc_types"]
    selected_doc_type = doc_types[0]
    for dt in doc_types:
        if dt.lower() in combined:
            selected_doc_type = dt
            break

    fiscal_period = extract_fiscal_period(combined)
    logger.info("Classified '%s' as ERP Domain: %s (Type: %s, Fiscal: %s)", filename, domain_choice, selected_doc_type, fiscal_period)
    return domain_choice, selected_doc_type, fiscal_period


def classify_query_erp_domain(query: str) -> Optional[str]:
    """Detect if a user query is specifically targeting an ERP Domain."""
    q_lower = query.lower()
    scores: Dict[str, int] = {k: 0 for k in ERP_DOMAINS.keys() if k != "general"}

    for domain, patterns in _DOMAIN_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, q_lower):
                scores[domain] += 1

    best = max(scores, key=scores.get)
    if scores[best] > 0:
        return best
    return None


def get_domain_rag_instructions(erp_domain: str) -> str:
    """
    Returns specialized RAG synthesis directives tailored to the specific ERP domain.
    Ensures mathematical accuracy for finance, policy clarity for HR, SLA compliance for contracts.
    """
    domain = erp_domain.lower() if erp_domain else "general"

    if domain == "finance":
        return (
            "ENTERPRISE DOMAIN: Finance & Accounting (F&A).\n"
            "- Perform exact numerical attribution: report line-item dollar amounts, tax rates, currencies, and invoice dates.\n"
            "- Cite the exact document and chunk index [n] for every balance, ledger entry, or payment term.\n"
            "- Never estimate, round, or extrapolate financial figures not explicitly present in the source chunks."
        )

    elif domain == "hr":
        return (
            "ENTERPRISE DOMAIN: Human Resources & Talent Management (HRMS).\n"
            "- Specify exact employee eligibility criteria, tenure requirements, approval workflows, and effective dates.\n"
            "- Maintain strict privacy boundaries and reference company handbook sections and policy numbers with [n].\n"
            "- Distinguish between mandatory employment conditions and discretionary benefits."
        )

    elif domain == "supply_chain":
        return (
            "ENTERPRISE DOMAIN: Supply Chain, Procurement & Logistics (SCM).\n"
            "- Detail exact vendor names, part numbers, unit quantities, lead times, and freight terms (Incoterms).\n"
            "- Verify supplier SLA benchmarks, inspection criteria, and penalty clauses with chunk citations [n]."
        )

    elif domain == "operations":
        return (
            "ENTERPRISE DOMAIN: Operations, Quality Assurance & Manufacturing (OPS).\n"
            "- Provide strict chronological step-by-step procedures, safety precautions, and equipment specifications.\n"
            "- Highlight ISO/OSHA compliance mandates and exact tolerance limits cited from SOP chunks [n]."
        )

    elif domain == "sales":
        return (
            "ENTERPRISE DOMAIN: Sales, CRM & Commercial Contracting.\n"
            "- Clarify Master Services Agreement (MSA) deliverables, milestone payment schedules, and statement of work deadlines.\n"
            "- Explicitly cite liability caps, warranty terms, and renewal conditions using [n]."
        )

    elif domain == "legal":
        return (
            "ENTERPRISE DOMAIN: Legal, Risk & Regulatory Compliance (GRC).\n"
            "- Quote exact statutory clauses, jurisdiction/governing law provisions, indemnification obligations, and audit rights.\n"
            "- Assess regulatory alignment (SOC 2, ISO 27001, GDPR, HIPAA) citing source articles with [n]."
        )

    return (
        "ENTERPRISE DOMAIN: Corporate Knowledge Base.\n"
        "- Synthesize clear, grounded business insights adhering strictly to source evidence with bracket citations [n]."
    )


def get_erp_metadata_summary() -> Dict[str, Any]:
    """Returns registry metadata for dashboard and client consumption."""
    return ERP_DOMAINS
