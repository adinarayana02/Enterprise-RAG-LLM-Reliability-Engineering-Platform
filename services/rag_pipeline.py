"""
services/rag_pipeline.py
------------------------
Orchestrates end-to-end RAG pipelines:
  Ingestion: file -> load -> clean -> split -> embed -> store -> registry
  Query:     question -> embed -> retrieve -> reliability pipeline -> LLM ->
             grounded answer + citations + real-time production RAG evaluation

Route handlers delegate all AI, retrieval, reliability, and evaluation logic
to this module.
"""

import time
import uuid
import re
from typing import Optional, Dict, Any, Tuple

from models.document import Document
from models.chat import ChatMessage
from services import document_registry
from services.document_loader import load_document, DocumentLoadError
from services.text_splitter import split_pages_into_chunks
from services.vector_store import add_chunks, delete_document as vector_delete_document
from services.retriever import retrieve, get_active_retrieval_config
from services.citation_service import build_citations, format_citations_for_prompt
from services.llm_service import build_context_block, generate_document_summary
from services.llm_provider import get_active_provider
from services.reliability_service import reliability_pipeline, ReliabilityError
from services.evaluation_service import evaluator_service
from services.security_service import prompt_injection_detector, pii_redactor
from services.guardrails_service import guardrails_engine
from services.erp_service import (
    classify_document_erp_domain,
    classify_query_erp_domain,
    get_domain_rag_instructions,
)
from services.memory import get_history_text, add_message
from utils.file_handler import save_file, delete_file, FileValidationError
from utils.logger import get_logger

logger = get_logger(__name__)


class PipelineError(Exception):
    """Raised for any user-facing pipeline failure."""


# ---------------------------------------------------------------------------
# Ingestion pipeline
# ---------------------------------------------------------------------------

def ingest_file(
    file,
    username: Optional[str] = None,
    generate_summary: bool = True,
    erp_domain: Optional[str] = None,
) -> Document:
    """
    Full ingestion pipeline for a single uploaded file.
    Steps:
      1. Validate file size and user quota
      2. Save to secure storage
      3. Classify into enterprise ERP domain & doc type
      4. Extract pages & split into tenant & domain tagged chunks
      5. Embed & store in ChromaDB with ERP domain metadata
      6. Persist document in SQLite database
    """
    from services.auth_service import get_user, log_audit
    from database.models import format_bytes

    clean_username = (username or "demo").strip().lower()
    user = get_user(clean_username)
    if not user:
        user = get_user("demo")

    company_name = getattr(user, "company_name", "Acme Global Inc.") if user else "Acme Global Inc."

    try:
        saved = save_file(file)
    except FileValidationError as e:
        raise PipelineError(str(e)) from e

    # 1. Enforce per-file size limit for this user
    if user:
        max_file_bytes = user.max_file_size_mb * 1024 * 1024
        if saved["size_bytes"] > max_file_bytes:
            delete_file(saved["stored_path"])
            raise PipelineError(
                f"File size ({format_bytes(saved['size_bytes'])}) exceeds your allowed limit of {user.max_file_size_mb} MB."
            )

        # 2. Enforce total storage quota limit
        current_used = document_registry.get_user_storage_bytes(user.id)
        max_quota_bytes = user.storage_quota_mb * 1024 * 1024
        if current_used + saved["size_bytes"] > max_quota_bytes:
            delete_file(saved["stored_path"])
            raise PipelineError(
                f"Upload would exceed your storage quota of {user.storage_quota_mb} MB (currently using {format_bytes(current_used)})."
            )

    document = Document(
        doc_id=saved["doc_id"],
        user_id=user.id if user else None,
        owner_username=user.username if user else clean_username,
        company_name=company_name,
        original_name=saved["original_name"],
        stored_path=saved["stored_path"],
        extension=saved["extension"],
        size_bytes=saved["size_bytes"],
        status="processing",
    )
    document_registry.register(document)

    try:
        pages = load_document(document.stored_path, document.extension)
        sample_text = pages[0][0] if pages else ""
        detected_domain, detected_type, detected_fiscal = classify_document_erp_domain(
            document.original_name, sample_text, erp_domain
        )
        document.erp_domain = detected_domain
        document.doc_type = detected_type
        document.fiscal_period = detected_fiscal

        chunks = split_pages_into_chunks(
            pages,
            document.doc_id,
            document.original_name,
            user_id=document.user_id,
            owner_username=document.owner_username,
            company_name=document.company_name,
            erp_domain=document.erp_domain,
            doc_type=document.doc_type,
            fiscal_period=document.fiscal_period,
        )

        if not chunks:
            raise PipelineError("Document produced no usable text chunks.")

        add_chunks(chunks)

        document.total_pages = len(pages)
        document.total_chunks = len(chunks)
        document.status = "processed"

        if generate_summary:
            try:
                full_text = "\n".join(p[0] for p in pages)
                summary = generate_document_summary(full_text)
                document.summary = summary
            except Exception as e:
                logger.warning("Summary generation skipped: %s", e)

        document_registry.update(
            document.doc_id,
            status="processed",
            total_pages=document.total_pages,
            total_chunks=document.total_chunks,
            summary=document.summary,
            erp_domain=document.erp_domain,
            doc_type=document.doc_type,
            fiscal_period=document.fiscal_period,
        )
        log_audit(
            username=document.owner_username,
            action="DOCUMENT_UPLOADED",
            details=f"Uploaded '{document.original_name}' [{document.erp_domain.upper()} - {document.doc_type}] ({format_bytes(document.size_bytes)}, {len(chunks)} chunks)",
        )
        logger.info(
            "Successfully ingested '%s' (%d chunks, domain=%s) for owner '%s'",
            document.original_name,
            len(chunks),
            document.erp_domain,
            document.owner_username,
        )
        return document

    except (DocumentLoadError, PipelineError) as e:
        document_registry.update(document.doc_id, status="failed", error_message=str(e))
        raise PipelineError(str(e)) from e
    except Exception as e:
        logger.exception("Unexpected ingestion failure for %s", document.original_name)
        document_registry.update(document.doc_id, status="failed", error_message=str(e))
        raise PipelineError(f"Unexpected error while processing document: {e}") from e


def delete_document_everywhere(
    doc_id: str,
    username: Optional[str] = None,
    is_admin: bool = False,
) -> bool:
    """Remove a document's vectors, file on disk, and database record, enforcing ownership checks."""
    from services.auth_service import log_audit

    doc = document_registry.get(doc_id)
    if not doc:
        return False

    # Privacy verification: standard users can only delete their own documents
    if username and not is_admin and doc.owner_username != username:
        raise PipelineError("Permission denied: You do not own this document.")

    vector_delete_document(doc_id)
    delete_file(doc.stored_path)
    document_registry.remove(doc_id)
    log_audit(
        username=username or doc.owner_username,
        action="DOCUMENT_DELETED",
        details=f"Deleted '{doc.original_name}' (doc_id={doc_id})",
    )
    logger.info("Removed document '%s' (%s) owned by '%s'", doc.original_name, doc_id, doc.owner_username)
    return True


# ---------------------------------------------------------------------------
# Query pipeline with Real-time RAG Evaluation & Reliability
# ---------------------------------------------------------------------------

def classify_query_intent_and_budget(question: str) -> Tuple[str, int, int]:
    """
    Classifies user query intent to dynamically adapt:
      1. Recommended top_k chunk retrieval depth
      2. Max output token budget for generation
      3. Generation latency & response precision

    Tiers:
      - 'factual': Direct definition, name, version, property (top_k=3, max_tokens=180)
      - 'procedural': Step-by-step instructions, how-to, setup, SQL syntax (top_k=5, max_tokens=320)
      - 'comprehensive': In-depth comparisons, full summaries, deep analysis (top_k=7, max_tokens=480)
      - 'standard': General question answering (top_k=5, max_tokens=280)
    """
    from services.evaluation_service import _ensure_string
    q_clean = _ensure_string(question).strip().lower()
    words = re.findall(r"\b\w+\b", q_clean)
    word_count = len(words)

    # 1. Comprehensive / Summary / Comparative intent
    if any(k in q_clean for k in [
        "compare", "difference between", "versus", "vs", "summarize", "summary",
        "overview", "all the types", "list all", "explain in detail", "architecture",
        "what the document about", "what is the document about", "table of contents"
    ]):
        return "comprehensive", 7, 480

    # 2. Procedural / How-To / Setup intent
    if any(k in q_clean for k in [
        "how to", "how do i", "how can i", "how would", "steps to", "steps for",
        "create a", "how to create", "syntax", "code example", "configure", "setup",
        "install", "guide", "procedure", "command to", "query to", "method"
    ]):
        return "procedural", 5, 320

    # 3. Factual / Direct Definition intent
    if word_count <= 8 and (
        any(q_clean.startswith(p) for p in ["what is", "what are", "define", "who is", "when was", "which", "where is", "is it"]) or
        any(k in q_clean for k in ["meaning of", "definition of", "purpose of", "stands for", "port", "version"])
    ):
        return "factual", 3, 180

    # 4. Standard QA
    return "standard", 5, 280


def answer_question(
    question: str,
    session_id: str,
    document_filter: Optional[str] = None,
    top_k: Optional[int] = None,
    user_filter: Optional[str] = None,
    is_admin: bool = False,
    erp_domain: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Full enterprise ERP RAG query turn:
      1. Security: Prompt injection inspection & PII redaction
      2. ERP Domain Classification: Auto-detect or enforce domain guidelines (Finance, HR, SCM, OPS, Sales, Legal)
      3. Query intent classification & dynamic token budgeting
      4. Semantic / Hybrid retrieval with active preset, RRF, multi-tenant isolation, and domain filtering
      5. LLM generation executed through the Reliability Layer with adaptive budgeting & domain prompting
      6. Real-time production RAG evaluation (Groundedness, Context Relevance, Citations, Grading)
      7. Telemetry and audit logging into results.csv
    """
    if not question or not question.strip():
        raise PipelineError("Question cannot be empty.")

    request_id = f"req_{uuid.uuid4().hex[:8]}"
    active_cfg = get_active_retrieval_config()
    setting_name = active_cfg.get("name", "Balanced")
    t_turn_start = time.perf_counter()

    # 1. Security Inspection: Multi-Layer Guardrails (Injection, Toxicity, Topic Rails, PII DLP)
    assessment = prompt_injection_detector.evaluate(question)
    guarded_question, guardrail_report = guardrails_engine.check_input(question)
    if guardrail_report.blocked:
        refusal_msg = f"Request blocked by Enterprise Guardrails: {guardrail_report.block_reason}"
        return {
            "answer": refusal_msg,
            "citations": [],
            "retrieved_chunks": [],
            "erp_domain": erp_domain or "general",
            "blocked": True,
            "security": {
                "prompt_injection_safe": assessment.is_safe,
                "pii_redacted_count": guardrail_report.pii_redacted_count,
                "guardrails": guardrail_report.to_dict(),
            },
            "usage": {"input_tokens": 0, "output_tokens": 12, "intent": "guardrail_block", "token_budget": 0},
        }

    safe_question = assessment.sanitized_text if not assessment.is_safe else guarded_question
    redacted_question, pii_map, pii_count = pii_redactor.redact(safe_question)
    pii_count += guardrail_report.pii_redacted_count

    # 2. ERP Domain Intent Resolution
    if erp_domain and erp_domain.lower() not in ("all", "all domains", "general corporate"):
        effective_domain = erp_domain.lower()
        search_domain = erp_domain.lower()
    else:
        detected_domain = classify_query_erp_domain(question)
        effective_domain = detected_domain or "general"
        search_domain = None

    domain_guidelines = get_domain_rag_instructions(effective_domain)

    # 3. Classify query intent & determine dynamic output token budget and retrieval depth
    intent_name, auto_top_k, max_output_tokens = classify_query_intent_and_budget(safe_question)
    effective_top_k = top_k or auto_top_k

    # 4. Retrieve candidates with adaptive depth, hybrid Reciprocal Rank Fusion, tenant isolation, and domain filtering
    retrieved = retrieve(
        safe_question,
        top_k=effective_top_k,
        document_filter=document_filter,
        user_filter=user_filter,
        is_admin=is_admin,
        erp_domain=search_domain,
    )
    provider = get_active_provider()

    # 5. Refusal handling if no documents / no chunks retrieved
    if not retrieved:
        answer_text = "I don't know based on the provided documents."
        elapsed_ms = (time.perf_counter() - t_turn_start) * 1000.0
        
        # Real-time evaluation of refusal
        eval_result = evaluator_service.evaluate(
            request_id=request_id,
            question=question,
            answer=answer_text,
            retrieved_chunks=[],
            latency_info={"first_token_ms": elapsed_ms, "total_ms": elapsed_ms, "retries": 0},
            tokens_info={"input_tokens": 0, "output_tokens": 12},
            retrieval_setting=f"{setting_name} ({intent_name})",
            provider=provider.provider_name,
            scenario="Production",
            source="user_chat",
            status="SUCCESS",
        )

        add_message(session_id, ChatMessage(role="user", content=question))
        add_message(session_id, ChatMessage(role="assistant", content=answer_text))

        return {
            "answer": answer_text,
            "citations": [],
            "retrieved_chunks": [],
            "erp_domain": effective_domain,
            "security": {
                "prompt_injection_safe": assessment.is_safe,
                "pii_redacted_count": pii_count,
            },
            "usage": {
                "input_tokens": 0,
                "output_tokens": 12,
                "intent": intent_name,
                "token_budget": max_output_tokens,
            },
            "evaluation": eval_result.to_dict(),
        }

    # 6. Construct prompt context with Domain Directives & citation mapping
    citations = build_citations(retrieved)
    raw_context = build_context_block(retrieved)
    context_block = f"{domain_guidelines}\n\nContext Chunks:\n{raw_context}"
    citation_list = format_citations_for_prompt(citations)
    history = get_history_text(session_id)

    # 7. Execute through LLM Reliability Pipeline with dynamic token budgeting
    retries_count = 0
    status = "SUCCESS"
    error_msg = None
    gen_result = None

    try:
        gen_result, rel_meta = reliability_pipeline.execute(
            provider.generate_answer,
            question=redacted_question,
            history=history,
            context=context_block,
            citation_list=citation_list,
            max_tokens=max_output_tokens,
        )
        retries_count = rel_meta.get("retries", 0)

    except ReliabilityError as e:
        status = e.error_type.value
        error_msg = str(e)
        logger.warning("Reliability layer intercepted request (%s): %s", status, e)
        raise PipelineError(f"[{status}] {e}") from e

    except Exception as e:
        status = "ERROR"
        error_msg = str(e)
        logger.exception("LLM generation request failed")
        raise PipelineError(f"Language model generation failed: {e}") from e

    turn_elapsed_ms = (time.perf_counter() - t_turn_start) * 1000.0
    first_token_ms = gen_result.get("first_token_ms", turn_elapsed_ms * 0.4)
    total_ms = gen_result.get("total_ms", turn_elapsed_ms)

    # Ensure answer is a clean string and restore any redacted PII
    raw_ans = gen_result.get("answer", "")
    if isinstance(raw_ans, list):
        gen_result["answer"] = "".join(str(p.get("text", p) if isinstance(p, dict) else p) for p in raw_ans)
    elif not isinstance(raw_ans, str):
        gen_result["answer"] = str(raw_ans)

    if pii_map:
        gen_result["answer"] = pii_redactor.restore(gen_result["answer"], pii_map)

    # Run Output Guardrails (Toxicity, Output PII DLP, Hallucination Gate)
    prelim_faith, _ = evaluator_service.evaluate_faithfulness(gen_result["answer"], retrieved)
    gen_result["answer"], guardrail_report = guardrails_engine.check_output(
        gen_result["answer"],
        faithfulness_score=prelim_faith,
        report=guardrail_report,
    )

    # 8. Real-time Production RAG Evaluation
    eval_result = evaluator_service.evaluate(
        request_id=request_id,
        question=question,
        answer=gen_result["answer"],
        retrieved_chunks=retrieved,
        latency_info={
            "first_token_ms": first_token_ms,
            "total_ms": total_ms,
            "retries": retries_count,
        },
        tokens_info={
            "input_tokens": gen_result.get("input_tokens", 0),
            "output_tokens": gen_result.get("output_tokens", 0),
        },
        retrieval_setting=f"{setting_name} ({intent_name})",
        provider=gen_result.get("provider", provider.provider_name),
        scenario="Production",
        source="user_chat",
        status=status,
        error_message=error_msg,
    )

    # 9. Update conversation memory
    add_message(session_id, ChatMessage(role="user", content=question))
    add_message(
        session_id,
        ChatMessage(role="assistant", content=gen_result["answer"], citations=citations),
    )

    return {
        "answer": gen_result["answer"],
        "citations": [c.to_dict() for c in citations],
        "erp_domain": effective_domain,
        "security": {
            "prompt_injection_safe": assessment.is_safe,
            "pii_redacted_count": pii_count,
            "guardrails": guardrail_report.to_dict(),
        },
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
        "usage": {
            "input_tokens": gen_result.get("input_tokens", 0),
            "output_tokens": gen_result.get("output_tokens", 0),
            "intent": intent_name,
            "token_budget": max_output_tokens,
        },
        "evaluation": eval_result.to_dict(),
    }
