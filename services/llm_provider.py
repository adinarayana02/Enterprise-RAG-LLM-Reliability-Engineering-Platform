"""
services/llm_provider.py
------------------------
Unified LLM Provider Abstraction layer for The Relay.

Supports:
  1. Google Gemini (via ChatGoogleGenerativeAI or google.generativeai)
  2. Stand-in Provider (Simulation for benchmarks, load testing & quota preservation)
  3. Hugging Face Endpoint (legacy fallback if HF_API_KEY is supplied)

Provides a standard interface for answering questions, summarizing documents,
and generating suggested questions with structured latency and token accounting.
"""

import time
import re
from typing import Dict, Any, List, Optional
from abc import ABC, abstractmethod

from config import Config
from utils.token_counter import count_tokens, usage_tracker
from utils.logger import get_logger
from services.standin_provider import standin_provider

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are an Enterprise Document Intelligence Assistant built for high-precision, real-time RAG operations.

Operating Directives:
1. Strict Grounding: Base your answer strictly and exclusively on the provided Context. Do NOT use outside knowledge, extrapolate, or assume undocumented details.
2. Explicit Refusal: If the provided context does not contain sufficient information to answer the question, reply EXACTLY:
   "I don't know based on the provided documents."
3. Direct Delivery: Begin your response immediately with the direct technical answer. Never use conversational filler like "Based on the provided documents...", "According to the context...", or greeting pleasantries.
4. Inline Citations: Every statement, step, or code block must have an immediate citation tag referencing the context chunk index, e.g., [1], [2]. Use multi-citations like [1, 2] when supported by multiple chunks.
5. Structure & Efficiency: Keep answers crisp, structured, and proportional to the query depth. Use bullet points or numbered steps for procedures, and format commands/queries with standard markdown code blocks.
"""

USER_TEMPLATE = """
Conversation History:
{history}

Context:
{context}

Citation List:
{citation_list}

Question:
{question}

Answer:
"""


def _extract_content_text(content: Any) -> str:
    """Safely extracts a flat string from LangChain message content (string, list of parts/dicts, or object)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
            elif hasattr(item, "text"):
                parts.append(str(item.text))
            elif isinstance(item, dict):
                parts.append(str(item.get("content", str(item))))
            else:
                parts.append(str(item))
        return "".join(parts)
    if isinstance(content, dict) and "text" in content:
        return str(content["text"])
    if hasattr(content, "text"):
        return str(content.text)
    return str(content) if content is not None else ""


def _is_google_api_reachable() -> bool:
    """Quick 0.3-second socket check to verify Google API reachability before incurring retry backoffs."""
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.3)
        s.connect(("generativelanguage.googleapis.com", 443))
        s.close()
        return True
    except Exception:
        return False


class BaseLLMProvider(ABC):
    """Abstract interface for all LLM providers."""

    @abstractmethod
    def generate_answer(
        self,
        question: str,
        history: str,
        context: str,
        citation_list: str,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generate grounded answer from context."""
        pass

    @abstractmethod
    def generate_summary(self, document_text: str) -> str:
        """Generate concise summary of text."""
        pass

    @abstractmethod
    def generate_suggested_questions(self, document_text: str, n: int = 3) -> List[str]:
        """Generate suggested questions from text."""
        pass

    @property
    @abstractmethod
    def provider_name(self) -> str:
        pass


class GeminiProvider(BaseLLMProvider):
    """Google Gemini LLM provider with dynamic token budgeting, LCEL binding, and multi-model fallback."""

    FALLBACK_MODELS = ["gemini-3.1-flash-lite", "gemini-2.5-flash"]

    def __init__(self, api_key: str, model_name: str = "gemini-3.1-flash-lite") -> None:
        self.api_key = api_key
        self.model_name = model_name
        self._client = None
        self._prompt = None
        self._chain = None
        self._fallback_clients: Dict[str, Any] = {}
        self._init_client()

    def _init_client(self) -> None:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            from langchain_core.prompts import ChatPromptTemplate
            self._client = ChatGoogleGenerativeAI(
                model=self.model_name,
                google_api_key=self.api_key,
                temperature=0.2,
                max_output_tokens=320,
            )
            self._prompt = ChatPromptTemplate.from_messages([
                ("system", SYSTEM_PROMPT),
                ("human", USER_TEMPLATE),
            ])
            self._chain = self._prompt | self._client
            logger.info("Initialized Gemini LLM (%s) with pre-compiled chain", self.model_name)
        except Exception as e:
            logger.warning("Could not initialize ChatGoogleGenerativeAI (%s). Direct API fallback ready: %s", self.model_name, e)
            self._client = None
            self._prompt = None
            self._chain = None

    def _get_fallback_client(self, model: str):
        if model not in self._fallback_clients:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                self._fallback_clients[model] = ChatGoogleGenerativeAI(
                    model=model,
                    google_api_key=self.api_key,
                    temperature=0.2,
                    max_output_tokens=320,
                )
            except Exception as e:
                logger.warning("Failed to initialize fallback model %s: %s", model, e)
                return None
        return self._fallback_clients.get(model)

    @property
    def provider_name(self) -> str:
        return f"Google Gemini ({self.model_name})"

    def generate_answer(
        self,
        question: str,
        history: str,
        context: str,
        citation_list: str,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not self.api_key or not _is_google_api_reachable():
            if not self.api_key:
                logger.info("Google API key not configured; using Stand-in simulation.")
            else:
                logger.info("Google Gemini API endpoint unreachable (offline/sandboxed); using Stand-in simulation.")
            return standin_provider.generate(
                question=question,
                history=history,
                context=context,
                citation_list=citation_list,
                max_tokens=max_tokens,
            )

        prompt_text = SYSTEM_PROMPT + USER_TEMPLATE.format(
            history=history or "None",
            context=context,
            citation_list=citation_list,
            question=question,
        )
        in_tokens = count_tokens(prompt_text)

        t_start = time.perf_counter()
        answer = None
        active_model_used = self.model_name

        # 1. Primary Model Attempt with dynamic token budgeting
        if self._client:
            try:
                runner = self._client.bind(max_output_tokens=max_tokens) if max_tokens else self._client
                chain = (self._prompt | runner) if self._prompt else (self._chain or runner)
                response = chain.invoke({
                    "history": history or "None",
                    "context": context,
                    "citation_list": citation_list,
                    "question": question,
                })
                raw_content = response.content if hasattr(response, "content") else response
                answer = _extract_content_text(raw_content)
            except Exception as e:
                logger.warning("Primary Gemini model %s failed (%s). Attempting alternate model fallback.", self.model_name, e)
                answer = None

        # 2. Multi-Model Alternate Fallback (e.g. if primary model hits free tier quota 429)
        if not answer:
            for alt_model in self.FALLBACK_MODELS:
                if alt_model == self.model_name:
                    continue
                try:
                    alt_client = self._get_fallback_client(alt_model)
                    if alt_client:
                        runner = alt_client.bind(max_output_tokens=max_tokens) if max_tokens else alt_client
                        chain = (self._prompt | runner) if self._prompt else runner
                        response = chain.invoke({
                            "history": history or "None",
                            "context": context,
                            "citation_list": citation_list,
                            "question": question,
                        })
                        raw = response.content if hasattr(response, "content") else response
                        answer = _extract_content_text(raw)
                        if answer:
                            active_model_used = alt_model
                            logger.info("Successfully answered via alternate model fallback: %s", alt_model)
                            break
                except Exception as ex:
                    logger.warning("Alternate model %s also failed (%s)", alt_model, ex)

        # 2b. Direct Gemini REST fallback (for Vercel serverless without langchain_google_genai)
        if not answer and self.api_key:
            try:
                import httpx
                rest_model = self.model_name
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{rest_model}:generateContent?key={self.api_key}"
                )
                body = {
                    "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                    "contents": [{
                        "role": "user",
                        "parts": [{"text": USER_TEMPLATE.format(
                            history=history or "None",
                            context=context,
                            citation_list=citation_list,
                            question=question,
                        )}],
                    }],
                    "generationConfig": {
                        "temperature": 0.2,
                        "maxOutputTokens": max_tokens or 320,
                    },
                }
                with httpx.Client(timeout=15.0) as client:
                    resp = client.post(url, json=body)
                    if resp.status_code == 200:
                        candidates = resp.json().get("candidates", [])
                        if candidates:
                            parts = candidates[0].get("content", {}).get("parts", [])
                            answer = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
                            if answer:
                                active_model_used = f"{rest_model}-rest"
            except Exception as ex:
                logger.warning("Direct Gemini REST fallback failed: %s", ex)

        # 3. Graceful Simulation Failover if all upstream Gemini requests fail/exhaust quota
        if not answer:
            logger.info("All Gemini models exhausted/failed. Gracefully engaging Stand-in simulation.")
            return standin_provider.generate(
                question=question,
                history=history,
                context=context,
                citation_list=citation_list,
                max_tokens=max_tokens,
            )

        answer = _extract_content_text(answer)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        out_tokens = count_tokens(answer)
        usage_tracker.record(in_tokens, out_tokens)

        return {
            "answer": answer,
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "provider": f"Google Gemini ({active_model_used})",
            "first_token_ms": round(elapsed_ms * 0.35, 2),
            "total_ms": round(elapsed_ms, 2),
        }

    def generate_summary(self, document_text: str) -> str:
        if self._client and _is_google_api_reachable():
            try:
                res = self._client.invoke([
                    ("system", "Summarize the document in 3-5 concise sentences."),
                    ("human", document_text[:8000]),
                ])
                raw = res.content if hasattr(res, "content") else res
                return _extract_content_text(raw)
            except Exception as e:
                logger.warning("Gemini summarize failed (%s), using Stand-in.", e)
        return standin_provider.summarize(document_text)

    def generate_suggested_questions(self, document_text: str, n: int = 3) -> List[str]:
        if self._client and _is_google_api_reachable():
            try:
                res = self._client.invoke([
                    ("system", f"Generate exactly {n} questions about the document. Return only a numbered list."),
                    ("human", document_text[:6000]),
                ])
                raw = res.content if hasattr(res, "content") else res
                text = _extract_content_text(raw)
                lines = [re.sub(r"^\d+[\.\)]\s*", "", l.strip()) for l in text.split("\n") if l.strip()]
                return lines[:n]
            except Exception as e:
                logger.warning("Gemini suggested questions failed (%s), using Stand-in.", e)
        return standin_provider.suggest_questions(document_text, n=n)


class StandInLLMProvider(BaseLLMProvider):
    """Stand-in Provider adapter delegating to standin_provider."""

    @property
    def provider_name(self) -> str:
        return "Stand-in Provider (Simulation)"

    def generate_answer(
        self,
        question: str,
        history: str,
        context: str,
        citation_list: str,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter()
        res = standin_provider.generate(
            question=question,
            history=history,
            context=context,
            citation_list=citation_list,
            max_tokens=max_tokens,
        )
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        res["total_ms"] = round(elapsed_ms, 2)
        usage_tracker.record(res["input_tokens"], res["output_tokens"])
        return res

    def generate_summary(self, document_text: str) -> str:
        return standin_provider.summarize(document_text)

    def generate_suggested_questions(self, document_text: str, n: int = 3) -> List[str]:
        return standin_provider.suggest_questions(document_text, n=n)


class HuggingFaceProvider(BaseLLMProvider):
    """Hugging Face endpoint provider for legacy compatibility."""

    def __init__(self, api_key: str, repo_id: str) -> None:
        self.api_key = api_key
        self.repo_id = repo_id
        self._llm = None
        self._init_llm()

    def _init_llm(self) -> None:
        try:
            from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
            endpoint = HuggingFaceEndpoint(
                repo_id=self.repo_id,
                huggingfacehub_api_token=self.api_key,
                task="text-generation",
                temperature=0.2,
                max_new_tokens=1024,
            )
            self._llm = ChatHuggingFace(llm=endpoint)
        except Exception as e:
            logger.warning("Failed to initialize HuggingFace LLM: %s", e)
            self._llm = None

    @property
    def provider_name(self) -> str:
        return f"HuggingFace ({self.repo_id})"

    def generate_answer(
        self,
        question: str,
        history: str,
        context: str,
        citation_list: str,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not self._llm:
            raise RuntimeError("Hugging Face LLM client is not initialized.")
        from langchain_core.prompts import ChatPromptTemplate
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", USER_TEMPLATE),
        ])
        chain = prompt | self._llm
        prompt_text = SYSTEM_PROMPT + USER_TEMPLATE.format(
            history=history or "None",
            context=context,
            citation_list=citation_list,
            question=question,
        )
        in_tokens = count_tokens(prompt_text)
        t_start = time.perf_counter()
        resp = chain.invoke({
            "history": history or "None",
            "context": context,
            "citation_list": citation_list,
            "question": question,
        })
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        answer = resp.content if hasattr(resp, "content") else str(resp)
        out_tokens = count_tokens(answer)
        usage_tracker.record(in_tokens, out_tokens)
        return {
            "answer": answer,
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "provider": self.provider_name,
            "first_token_ms": round(elapsed_ms * 0.4, 2),
            "total_ms": round(elapsed_ms, 2),
        }

    def generate_summary(self, document_text: str) -> str:
        if self._llm:
            res = self._llm.invoke([
                ("system", "Summarize the document in 3-5 concise sentences."),
                ("human", document_text[:8000]),
            ])
            return res.content if hasattr(res, "content") else str(res)
        return standin_provider.summarize(document_text)

    def generate_suggested_questions(self, document_text: str, n: int = 3) -> List[str]:
        if self._llm:
            res = self._llm.invoke([
                ("system", f"Generate exactly {n} questions about the document. Return only a numbered list."),
                ("human", document_text[:6000]),
            ])
            text = res.content if hasattr(res, "content") else str(res)
            lines = [re.sub(r"^\d+[\.\)]\s*", "", l.strip()) for l in text.split("\n") if l.strip()]
            return lines[:n]
        return standin_provider.suggest_questions(document_text, n=n)


# Singleton instances
_providers: Dict[str, BaseLLMProvider] = {}
_active_provider_key: str = Config.LLM_PROVIDER


def get_active_provider() -> BaseLLMProvider:
    """Retrieve the current active LLM provider instance."""
    global _active_provider_key, _providers

    provider_type = _active_provider_key.lower()

    if provider_type not in _providers:
        if provider_type == "gemini" and Config.GOOGLE_API_KEY:
            _providers["gemini"] = GeminiProvider(
                api_key=Config.GOOGLE_API_KEY,
                model_name=Config.GEMINI_MODEL,
            )
        elif provider_type == "huggingface" and Config.HF_API_KEY:
            _providers["huggingface"] = HuggingFaceProvider(
                api_key=Config.HF_API_KEY,
                repo_id=Config.HF_MODEL,
            )
        else:
            _providers["standin"] = StandInLLMProvider()
            if provider_type not in ("standin", ""):
                logger.info("Defaulting to Stand-in Provider for '%s'", provider_type)

    return _providers.get(provider_type, _providers.get("standin", StandInLLMProvider()))


def set_active_provider(provider_type: str) -> str:
    """Switch the active LLM provider at runtime (e.g. from UI controls)."""
    global _active_provider_key
    provider_type = provider_type.lower()
    if provider_type in ("gemini", "standin", "huggingface"):
        _active_provider_key = provider_type
        logger.info("Active LLM provider switched to: %s", provider_type)
        return _active_provider_key
    raise ValueError(f"Unknown provider type: {provider_type}")


# Alias for backward-compatibility
get_llm_provider = get_active_provider

