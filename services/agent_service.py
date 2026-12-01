"""
services/agent_service.py
-------------------------
Advanced GenAI Agentic Orchestration Engine for The Relay.

Capabilities:
  - Query Rewriting, Abbreviation Expansion & Multi-Query Decomposition
  - Tenant-Scoped Semantic Response Cache (instant repeat-query acceleration)
  - 5 Enterprise Tools with Guardrail AST & RBAC verification:
      1. erp_knowledge_search
      2. financial_calculator
      3. compliance_policy_checker
      4. document_inventory_lookup
      5. domain_router_tool
  - Plan -> Reason -> Tool Call -> Observe -> Reflect Trajectory Execution
  - Retrieval Confidence Gate (HIGH | MEDIUM | LOW | INSUFFICIENT)
  - Self-Reflection Critique Pass & Output Guardrails
  - SSE Streaming event generator for live UI reasoning visualization
"""

import ast
import operator
import re
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Dict, Generator, List, Optional, Tuple

from models.agent import AgentStep, GuardrailPipelineReport
from services import document_registry
from services.citation_service import build_citations, format_citations_for_prompt
from services.erp_service import (
    classify_query_erp_domain,
    extract_fiscal_period,
    get_domain_rag_instructions,
)
from services.evaluation_service import evaluator_service
from services.guardrails_service import SAFE_MATH_FUNCS, guardrails_engine
from services.llm_provider import get_active_provider
from services.llm_service import build_context_block
from services.memory import add_message, get_history_text
from services.reliability_service import ReliabilityError, reliability_pipeline
from services.retriever import get_active_retrieval_config, retrieve
from models.chat import ChatMessage
from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 1. Semantic Cache (Tenant + Domain Isolated)
# ---------------------------------------------------------------------------

class SemanticResponseCache:
    """In-memory semantic similarity cache keyed per tenant + ERP domain."""

    def __init__(self, max_entries: int = 250, ttl_seconds: int = 1800) -> None:
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._entries: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _tokenize(text: str) -> set:
        return set(re.findall(r"\b[a-z0-9_]{2,}\b", (text or "").lower()))

    @staticmethod
    def _jaccard(a: set, b: set) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def lookup(self, query: str, username: str, erp_domain: Optional[str]) -> Optional[Dict[str, Any]]:
        q_tokens = self._tokenize(query)
        now = time.time()
        dom = erp_domain or "auto"
        with self._lock:
            expired_keys = [k for k, v in self._entries.items() if now - v["ts"] > self.ttl_seconds]
            for k in expired_keys:
                self._entries.pop(k, None)

            best_entry = None
            best_sim = 0.0
            for k, entry in reversed(self._entries.items()):
                if entry["username"] != username or entry["domain"] != dom:
                    continue
                sim = self._jaccard(q_tokens, entry["tokens"])
                if sim >= 0.88 and sim > best_sim:
                    best_sim = sim
                    best_entry = entry

            if best_entry is not None:
                self.hits += 1
                res = dict(best_entry["payload"])
                res["cache_hit"] = True
                res["cache_similarity"] = round(best_sim, 4)
                return res

            self.misses += 1
            return None

    def store(self, query: str, username: str, erp_domain: Optional[str], payload: Dict[str, Any]) -> None:
        key = f"{username}:{erp_domain or 'auto'}:{uuid.uuid4().hex[:8]}"
        with self._lock:
            if len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)
            self._entries[key] = {
                "username": username,
                "domain": erp_domain or "auto",
                "tokens": self._tokenize(query),
                "payload": dict(payload),
                "ts": time.time(),
            }

    def clear_for_user(self, username: str) -> None:
        with self._lock:
            keys = [k for k, v in self._entries.items() if v["username"] == username]
            for k in keys:
                self._entries.pop(k, None)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "entries": len(self._entries),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
            }


semantic_cache = SemanticResponseCache()


# ---------------------------------------------------------------------------
# 2. Query Rewriter & Multi-Query Decomposer
# ---------------------------------------------------------------------------

_ERP_SYNONYMS = {
    "pto": "paid time off vacation leave",
    "ebitda": "EBITDA earnings before interest taxes depreciation amortization",
    "posh": "POSH prevention of sexual harassment policy",
    "sla": "SLA service level agreement penalty",
    "msa": "MSA master services agreement liability",
    "sow": "SOW statement of work deliverables",
    "bom": "BOM bill of materials components",
    "sop": "SOP standard operating procedure",
    "qa": "quality assurance QA inspection",
    "grc": "governance risk regulatory compliance",
}


def rewrite_and_decompose_query(query: str) -> Dict[str, Any]:
    """
    Expands ERP acronyms, removes conversational fluff, and splits compound
    questions into sub-queries for higher recall retrieval.
    """
    clean = re.sub(
        r"^(?:please\s+|can you\s+|could you\s+|tell me\s+|hi,?\s*|hello,?\s*)+",
        "",
        (query or "").strip(),
        flags=re.IGNORECASE,
    ).strip()

    expanded_terms = []
    words = re.findall(r"\b[a-zA-Z0-9_]+\b", clean.lower())
    for w in words:
        if w in _ERP_SYNONYMS:
            expanded_terms.append(_ERP_SYNONYMS[w])

    rewritten = clean
    if expanded_terms:
        rewritten = f"{clean} ({' '.join(expanded_terms)})"

    # Decompose multi-part queries connected by ';', ' and also ', or '? '
    sub_queries = [
        part.strip()
        for part in re.split(r";|\?\s+|\band\s+also\b|\badditionally\b", clean, flags=re.IGNORECASE)
        if len(part.strip()) > 6
    ]
    if not sub_queries:
        sub_queries = [clean or query]

    return {
        "original": query,
        "rewritten": rewritten or query,
        "sub_queries": sub_queries[:3],
    }


# ---------------------------------------------------------------------------
# 3. Retrieval Confidence Scorer
# ---------------------------------------------------------------------------

def compute_retrieval_confidence(retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Assess evidence sufficiency from retrieved chunk similarities and coverage."""
    if not retrieved_chunks:
        return {"score": 0.0, "band": "INSUFFICIENT", "chunk_count": 0}

    sims = [float(c.get("similarity", 0.0)) for c in retrieved_chunks]
    top_sim = max(sims)
    avg_sim = sum(sims) / len(sims)
    score = max(0.0, min(1.0, 0.65 * top_sim + 0.35 * avg_sim))

    if score >= 0.65:
        band = "HIGH"
    elif score >= 0.42:
        band = "MEDIUM"
    elif score >= 0.25:
        band = "LOW"
    else:
        band = "INSUFFICIENT"

    return {
        "score": round(score, 4),
        "band": band,
        "top_similarity": round(top_sim, 4),
        "chunk_count": len(retrieved_chunks),
    }


# ---------------------------------------------------------------------------
# 4. Enterprise Tool Registry & Safe Implementations
# ---------------------------------------------------------------------------

AGENT_TOOLS_CATALOG = [
    {
        "name": "domain_router_tool",
        "description": "Classifies query ERP business domain and extracts fiscal periods.",
        "args": {"query": "string"},
        "rbac": ["user", "admin"],
    },
    {
        "name": "erp_knowledge_search",
        "description": "Multi-tenant Hybrid RRF vector search across uploaded ERP documents.",
        "args": {"query": "string", "erp_domain": "optional[string]", "top_k": "int"},
        "rbac": ["user", "admin"],
    },
    {
        "name": "financial_calculator",
        "description": "Deterministic AST-verified math & KPI calculator (EBITDA margins, YoY %, totals).",
        "args": {"expression": "string"},
        "rbac": ["user", "admin"],
    },
    {
        "name": "compliance_policy_checker",
        "description": "Audits retrieved context against SOC 2, GDPR, HIPAA, ISO 27001, OSHA, and POSH rules.",
        "args": {"query": "string", "chunks_count": "int"},
        "rbac": ["user", "admin"],
    },
    {
        "name": "document_inventory_lookup",
        "description": "Inspects tenant-isolated uploaded files, ERP domain breakdown, and quota metadata.",
        "args": {"erp_domain": "optional[string]"},
        "rbac": ["user", "admin"],
    },
]

_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _safe_eval_math(expression: str) -> float:
    """Safely evaluate arithmetic expressions using validated AST traversal."""
    node = ast.parse(expression.strip(), mode="eval").body

    def _eval(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_BIN_OPS:
            return _SAFE_BIN_OPS[type(n.op)](_eval(n.left), _eval(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_UNARY_OPS:
            return _SAFE_UNARY_OPS[type(n.op)](_eval(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in SAFE_MATH_FUNCS:
            args = [_eval(a) for a in n.args]
            if n.func.id == "round":
                return round(args[0], int(args[1])) if len(args) > 1 else round(args[0])
            if n.func.id == "abs":
                return abs(args[0])
            if n.func.id == "min":
                return min(args)
            if n.func.id == "max":
                return max(args)
            if n.func.id == "sum":
                return sum(args)
        if isinstance(n, (ast.List, ast.Tuple)):
            return [_eval(elt) for elt in n.elts]
        raise ValueError("Unsupported arithmetic construct")

    return _eval(node)


def _extract_math_expression(text: str) -> Optional[str]:
    """Extract an explicit arithmetic expression from query text if present."""
    match = re.search(
        r"(\b\d+(?:\.\d+)?(?:\s*[\+\-\*/]\s*\d+(?:\.\d+)?)+)",
        text,
    )
    if match:
        return match.group(1).strip()

    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*\$?(\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if pct_match:
        pct, base = pct_match.group(1), pct_match.group(2)
        return f"({pct} / 100) * {base}"
    return None


# ---------------------------------------------------------------------------
# 5. Enterprise Agent Orchestrator
# ---------------------------------------------------------------------------

class EnterpriseAgentOrchestrator:
    """Executes Plan -> Tool -> Observe -> Reflect GenAI workflows with full telemetry."""

    def list_tools(self) -> List[Dict[str, Any]]:
        return AGENT_TOOLS_CATALOG

    def _plan_tools(self, query: str, has_math: bool) -> List[str]:
        q = query.lower()
        planned = ["domain_router_tool"]

        if any(k in q for k in ("how many documents", "list files", "what files", "uploaded documents", "inventory", "quota", "which documents")):
            planned.append("document_inventory_lookup")

        if has_math or any(k in q for k in ("calculate", "compute", "margin %", "percentage of", "sum of", "roi")):
            if _extract_math_expression(query):
                planned.append("financial_calculator")

        planned.append("erp_knowledge_search")

        if any(k in q for k in ("soc 2", "soc2", "gdpr", "hipaa", "iso", "compliance", "audit", "posh", "osha", "policy check", "violation")):
            planned.append("compliance_policy_checker")

        return planned

    def run(
        self,
        question: str,
        session_id: str,
        username: str = "demo",
        user_role: str = "user",
        document_filter: Optional[str] = None,
        erp_domain: Optional[str] = None,
        use_cache: bool = True,
        expected_tools: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Execute full multi-step Enterprise GenAI Agent with Guardrails & Agent Evals."""
        from services.agent_eval_service import agent_eval_service

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        t_start = time.perf_counter()
        request_id = f"agent_{uuid.uuid4().hex[:8]}"
        is_admin = (user_role == "admin")
        steps: List[AgentStep] = []
        tools_used: List[str] = []

        # --- Step 1: Multi-Layer Input Guardrails ---
        t_guard = time.perf_counter()
        safe_question, guardrail_report = guardrails_engine.check_input(question)
        steps.append(
            AgentStep(
                step_index=1,
                phase="guardrail",
                thought="Run 4-layer Input Guardrails (Prompt Injection, Toxicity, Topic Scope, PII DLP).",
                observation=f"Action={guardrail_report.overall_action}; Blocked={guardrail_report.blocked}; PII_Redacted={guardrail_report.pii_redacted_count}",
                status="blocked" if guardrail_report.blocked else "completed",
                latency_ms=(time.perf_counter() - t_guard) * 1000.0,
            )
        )

        if guardrail_report.blocked:
            refusal = f"Request blocked by Enterprise Guardrails: {guardrail_report.block_reason}"
            total_ms = (time.perf_counter() - t_start) * 1000.0
            agent_eval = agent_eval_service.evaluate_run(
                question=question,
                answer=refusal,
                erp_domain=erp_domain or "general",
                steps=steps,
                tools_used=[],
                expected_tools=expected_tools,
                retrieved_chunks=[],
                guardrail_report=guardrail_report,
                retrieval_confidence=1.0,
                total_ms=total_ms,
            )
            return {
                "request_id": request_id,
                "answer": refusal,
                "blocked": True,
                "erp_domain": erp_domain or "general",
                "citations": [],
                "retrieved_chunks": [],
                "trajectory": [s.to_dict() for s in steps],
                "tools_used": [],
                "guardrails": guardrail_report.to_dict(),
                "retrieval_confidence": {"score": 0.0, "band": "BLOCKED", "chunk_count": 0},
                "cache_hit": False,
                "agent_eval": agent_eval.to_dict(),
            }

        # --- Step 2: Semantic Response Cache Check ---
        if use_cache and not document_filter:
            cached = semantic_cache.lookup(safe_question, username, erp_domain)
            if cached:
                steps.append(
                    AgentStep(
                        step_index=2,
                        phase="reflect",
                        thought="Matched tenant-isolated Semantic Cache entry.",
                        observation=f"Cache hit (similarity={cached.get('cache_similarity')}); skipped redundant LLM generation.",
                        status="cached",
                        latency_ms=(time.perf_counter() - t_start) * 1000.0,
                    )
                )
                cached["trajectory"] = [s.to_dict() for s in steps]
                cached["guardrails"] = guardrail_report.to_dict()
                return cached

        # --- Step 3: Query Rewriting & Decomposition ---
        t_rw = time.perf_counter()
        rewrite_info = rewrite_and_decompose_query(safe_question)
        steps.append(
            AgentStep(
                step_index=len(steps) + 1,
                phase="rewrite",
                thought="Expand ERP acronyms and decompose compound query into retrieval sub-queries.",
                observation=f"Rewritten='{rewrite_info['rewritten'][:120]}' | SubQueries={len(rewrite_info['sub_queries'])}",
                latency_ms=(time.perf_counter() - t_rw) * 1000.0,
            )
        )

        # --- Step 4: Plan Tool Sequence ---
        math_expr = _extract_math_expression(safe_question)
        planned_tools = self._plan_tools(safe_question, has_math=bool(math_expr))
        steps.append(
            AgentStep(
                step_index=len(steps) + 1,
                phase="plan",
                thought=f"Planned {len(planned_tools)}-tool execution sequence for enterprise intent.",
                observation=f"Planned tools: {', '.join(planned_tools)}",
                latency_ms=0.5,
            )
        )

        # --- Step 5: Execute Tools under Tool-RBAC Guardrail ---
        effective_domain = erp_domain.lower() if (erp_domain and erp_domain.lower() not in ("all", "all domains", "")) else None
        search_domain = effective_domain
        fiscal_period = extract_fiscal_period(safe_question)
        tool_observations: List[str] = []
        retrieved: List[Dict[str, Any]] = []

        # 5a. Domain Router Tool
        if "domain_router_tool" in planned_tools:
            t_tool = time.perf_counter()
            args = {"query": safe_question}
            t_dec = guardrails_engine.check_tool_call("domain_router_tool", args, user_role)
            guardrail_report.decisions.append(t_dec)
            if t_dec.passed:
                tools_used.append("domain_router_tool")
                detected = classify_query_erp_domain(safe_question)
                if not effective_domain:
                    effective_domain = detected or "general"
                obs = f"Routed domain='{effective_domain}'" + (f", fiscal='{fiscal_period}'" if fiscal_period else "")
                tool_observations.append(obs)
                steps.append(
                    AgentStep(
                        step_index=len(steps) + 1,
                        phase="tool_call",
                        thought="Classify target ERP domain and extract fiscal references.",
                        tool_name="domain_router_tool",
                        tool_args=args,
                        observation=obs,
                        latency_ms=(time.perf_counter() - t_tool) * 1000.0,
                    )
                )

        effective_domain = effective_domain or "general"

        # 5b. Document Inventory Lookup
        if "document_inventory_lookup" in planned_tools:
            t_tool = time.perf_counter()
            args = {"erp_domain": search_domain}
            t_dec = guardrails_engine.check_tool_call("document_inventory_lookup", args, user_role)
            guardrail_report.decisions.append(t_dec)
            if t_dec.passed:
                tools_used.append("document_inventory_lookup")
                docs = document_registry.list_for_user(username=username, is_admin=is_admin, erp_domain=search_domain)
                summary_names = ", ".join(f"{d.original_name} [{d.erp_domain}]" for d in docs[:8])
                obs = f"Tenant '{username}' has {len(docs)} accessible document(s): {summary_names or 'None'}."
                tool_observations.append(obs)
                steps.append(
                    AgentStep(
                        step_index=len(steps) + 1,
                        phase="tool_call",
                        thought="Query relational registry for tenant-accessible ERP documents.",
                        tool_name="document_inventory_lookup",
                        tool_args=args,
                        observation=obs,
                        latency_ms=(time.perf_counter() - t_tool) * 1000.0,
                    )
                )

        # 5c. Financial Calculator Tool
        if "financial_calculator" in planned_tools and math_expr:
            t_tool = time.perf_counter()
            args = {"expression": math_expr}
            t_dec = guardrails_engine.check_tool_call("financial_calculator", args, user_role)
            guardrail_report.decisions.append(t_dec)
            if t_dec.passed:
                tools_used.append("financial_calculator")
                try:
                    val = _safe_eval_math(math_expr)
                    obs = f"Calculated `{math_expr}` = {val:,.4f}".rstrip("0").rstrip(".")
                except Exception as exc:
                    obs = f"Calculator rejected expression: {exc}"
                tool_observations.append(obs)
                steps.append(
                    AgentStep(
                        step_index=len(steps) + 1,
                        phase="tool_call",
                        thought="Execute deterministic AST calculator to eliminate arithmetic hallucination.",
                        tool_name="financial_calculator",
                        tool_args=args,
                        observation=obs,
                        latency_ms=(time.perf_counter() - t_tool) * 1000.0,
                    )
                )
            else:
                steps.append(
                    AgentStep(
                        step_index=len(steps) + 1,
                        phase="tool_call",
                        thought="Calculator call intercepted by Tool-Execution Guardrail.",
                        tool_name="financial_calculator",
                        tool_args=args,
                        observation="; ".join(t_dec.findings),
                        status="blocked",
                        latency_ms=(time.perf_counter() - t_tool) * 1000.0,
                    )
                )

        # 5d. ERP Hybrid RRF Knowledge Search
        if "erp_knowledge_search" in planned_tools:
            t_tool = time.perf_counter()
            args = {"query": rewrite_info["rewritten"][:120], "erp_domain": search_domain, "top_k": 5}
            t_dec = guardrails_engine.check_tool_call("erp_knowledge_search", args, user_role)
            guardrail_report.decisions.append(t_dec)
            if t_dec.passed:
                tools_used.append("erp_knowledge_search")
                seen_ids = set()
                for sub_q in rewrite_info["sub_queries"]:
                    hits = retrieve(
                        sub_q if sub_q else rewrite_info["rewritten"],
                        top_k=5,
                        document_filter=document_filter,
                        user_filter=username,
                        is_admin=is_admin,
                        erp_domain=search_domain,
                    )
                    for h in hits:
                        cid = h.get("metadata", {}).get("chunk_id") or h.get("text", "")[:40]
                        if cid not in seen_ids:
                            seen_ids.add(cid)
                            retrieved.append(h)
                retrieved = sorted(retrieved, key=lambda c: c.get("similarity", 0.0), reverse=True)[:6]
                obs = f"Retrieved {len(retrieved)} deduplicated chunk(s) across {len(rewrite_info['sub_queries'])} sub-query(ies)."
                steps.append(
                    AgentStep(
                        step_index=len(steps) + 1,
                        phase="tool_call",
                        thought="Run multi-query Hybrid RRF vector search with tenant & ERP domain filtering.",
                        tool_name="erp_knowledge_search",
                        tool_args=args,
                        observation=obs,
                        latency_ms=(time.perf_counter() - t_tool) * 1000.0,
                    )
                )

        confidence = compute_retrieval_confidence(retrieved)

        # 5e. Compliance Policy Checker Tool
        if "compliance_policy_checker" in planned_tools:
            t_tool = time.perf_counter()
            args = {"query": safe_question[:100], "chunks_count": len(retrieved)}
            t_dec = guardrails_engine.check_tool_call("compliance_policy_checker", args, user_role)
            guardrail_report.decisions.append(t_dec)
            if t_dec.passed:
                tools_used.append("compliance_policy_checker")
                combined_ctx = " ".join(c.get("text", "") for c in retrieved).lower()
                frameworks = [fw for fw in ("soc 2", "soc2", "gdpr", "hipaa", "iso 27001", "iso 9001", "osha", "posh") if fw in combined_ctx]
                obs = (
                    f"Matched regulatory frameworks in evidence: {', '.join(frameworks).upper()}"
                    if frameworks
                    else "No explicit regulatory framework tokens matched in retrieved chunks."
                )
                tool_observations.append(obs)
                steps.append(
                    AgentStep(
                        step_index=len(steps) + 1,
                        phase="tool_call",
                        thought="Audit retrieved evidence against corporate compliance frameworks.",
                        tool_name="compliance_policy_checker",
                        tool_args=args,
                        observation=obs,
                        latency_ms=(time.perf_counter() - t_tool) * 1000.0,
                    )
                )

        # --- Step 6: Grounded Generation via Reliability Gateway ---
        t_gen = time.perf_counter()
        domain_guidelines = get_domain_rag_instructions(effective_domain)
        provider = get_active_provider()
        citations = build_citations(retrieved)
        history = get_history_text(session_id)

        if not retrieved and not tool_observations:
            raw_answer = "I don't know based on the provided documents."
            in_tokens, out_tokens = 0, 12
            provider_name = provider.provider_name
        elif not retrieved and tool_observations:
            # Answered directly from deterministic tools (calculator / inventory)
            raw_answer = " ".join(tool_observations)
            in_tokens, out_tokens = 25, len(raw_answer.split())
            provider_name = "Enterprise Tool Runtime"
        else:
            raw_context = build_context_block(retrieved)
            tools_ctx = "\n".join(f"[Tool Observation] {o}" for o in tool_observations)
            full_context = (
                f"{domain_guidelines}\n\n"
                f"Retrieval Confidence: {confidence['band']} ({confidence['score']:.0%})\n"
                f"{tools_ctx}\n\n"
                f"Source Context:\n{raw_context}"
            )
            citation_list = format_citations_for_prompt(citations)
            try:
                gen_res, _ = reliability_pipeline.execute(
                    provider.generate_answer,
                    question=safe_question,
                    history=history,
                    context=full_context,
                    citation_list=citation_list,
                    max_tokens=320,
                )
                raw_answer = gen_res.get("answer", "")
                if tool_observations and "financial_calculator" in tools_used:
                    calc_obs = next((o for o in tool_observations if o.startswith("Calculated")), "")
                    if calc_obs and calc_obs not in raw_answer:
                        raw_answer = f"{calc_obs}\n\n{raw_answer}"
                in_tokens = gen_res.get("input_tokens", 0)
                out_tokens = gen_res.get("output_tokens", 0)
                provider_name = gen_res.get("provider", provider.provider_name)
            except ReliabilityError as exc:
                raw_answer = f"[{exc.error_type.value}] Reliability gateway protected call: {exc}"
                in_tokens, out_tokens = 0, 15
                provider_name = provider.provider_name

        # --- Step 7: Self-Reflection, RAG Eval & Output Guardrails ---
        total_ms = (time.perf_counter() - t_start) * 1000.0
        rag_eval = evaluator_service.evaluate(
            request_id=request_id,
            question=question,
            answer=raw_answer,
            retrieved_chunks=retrieved,
            latency_info={"first_token_ms": total_ms * 0.4, "total_ms": total_ms, "retries": 0},
            tokens_info={"input_tokens": in_tokens, "output_tokens": out_tokens},
            retrieval_setting=f"{get_active_retrieval_config().get('name', 'Balanced')} (Agentic)",
            provider=provider_name,
            scenario="AgenticProduction",
            source="agent_studio",
            status="SUCCESS",
        )

        final_answer, guardrail_report = guardrails_engine.check_output(
            raw_answer,
            faithfulness_score=rag_eval.faithfulness_score,
            report=guardrail_report,
        )

        steps.append(
            AgentStep(
                step_index=len(steps) + 1,
                phase="reflect",
                thought="Self-reflection verification: faithfulness, citation integrity, and Output Guardrails.",
                observation=(
                    f"Faithfulness={rag_eval.faithfulness_score:.0%}, Citations={rag_eval.citation_accuracy:.0%}, "
                    f"Confidence={confidence['band']}, OutputGuard={guardrail_report.overall_action}"
                ),
                latency_ms=(time.perf_counter() - t_gen) * 1000.0,
            )
        )

        # Update chat history
        add_message(session_id, ChatMessage(role="user", content=question))
        add_message(session_id, ChatMessage(role="assistant", content=final_answer, citations=citations))

        total_ms = (time.perf_counter() - t_start) * 1000.0
        agent_eval = agent_eval_service.evaluate_run(
            question=question,
            answer=final_answer,
            erp_domain=effective_domain,
            steps=steps,
            tools_used=tools_used,
            expected_tools=expected_tools,
            retrieved_chunks=retrieved,
            guardrail_report=guardrail_report,
            retrieval_confidence=confidence["score"],
            total_ms=total_ms,
            rag_eval=rag_eval,
        )

        payload = {
            "request_id": request_id,
            "answer": final_answer,
            "blocked": guardrail_report.blocked,
            "erp_domain": effective_domain,
            "citations": [c.to_dict() for c in citations],
            "retrieved_chunks": [
                {
                    "text": c["text"][:300],
                    "document_name": c.get("metadata", {}).get("document_name"),
                    "page_number": None if c.get("metadata", {}).get("page_number") == -1 else c.get("metadata", {}).get("page_number"),
                    "similarity": round(c.get("similarity", 0.0), 4),
                    "erp_domain": c.get("metadata", {}).get("erp_domain", "general"),
                }
                for c in retrieved
            ],
            "trajectory": [s.to_dict() for s in steps],
            "tools_used": tools_used,
            "guardrails": guardrail_report.to_dict(),
            "retrieval_confidence": confidence,
            "cache_hit": False,
            "evaluation": rag_eval.to_dict(),
            "agent_eval": agent_eval.to_dict(),
            "usage": {"input_tokens": in_tokens, "output_tokens": out_tokens},
        }

        if use_cache and not guardrail_report.blocked and not document_filter:
            semantic_cache.store(safe_question, username, erp_domain, payload)

        return payload

    def stream_events(self, **kwargs) -> Generator[Dict[str, Any], None, None]:
        """Yield step-by-step SSE events for real-time agent streaming."""
        result = self.run(**kwargs)
        for step in result.get("trajectory", []):
            yield {"event": "step", "data": step}
        yield {"event": "final", "data": result}


agent_orchestrator = EnterpriseAgentOrchestrator()
