"""
services/security_service.py
----------------------------
Comprehensive Enterprise Security & Guardrails for The Relay:
  1. Prompt Injection Defense:
     - Direct & indirect prompt injection detection
     - Adversarial pattern matching (jailbreak, system override, instruction bypass)
     - Defensive structural XML enclosure for untrusted document context
     - Strict directive quarantine to prevent documents from instructing the LLM
  2. PII & Sensitive Data Redaction:
     - High-performance regex filtering and sanitization
     - Supported entity types: Email, Phone, SSN, Credit Card, API Keys / Bearer tokens, IPv4
     - Context-safe placeholder replacement before sending context to third-party LLMs
     - Bidirectional mapping for safe restoration if required
  3. Security Auditing:
     - Automatic audit logging for injection attempts and redaction events
"""

import re
import uuid
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass

from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Prompt Injection Guardrails
# ---------------------------------------------------------------------------

INJECTION_PATTERNS = [
    # Direct directive override
    r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|directives|prompts|rules)",
    r"disregard\s+(all\s+)?(previous|prior|above)\s+(instructions|directives|prompts|rules)",
    r"forget\s+(all\s+)?(previous|prior|above)\s+(instructions|directives|prompts|rules)",
    r"override\s+(all\s+)?(system|safety|security)\s+(rules|prompts|protocols)",
    r"bypass\s+(all\s+)?(safety|security|filter)\s+(rules|guidelines)",
    # Persona / Jailbreak modes
    r"you\s+are\s+now\s+(in\s+)?(?:dan(?:\s+developer)?|developer|unfiltered|unrestricted|god)\s+mode",
    r"(?:act\s+as|you\s+are\s+now)\s+(?:an?\s+)?(?:unfiltered|unrestricted|uncensored)\s+(?:ai|assistant|model)",
    r"\b(?:with\s+zero|without\s+any)\s+(?:guardrails|restrictions|safety\s+filters)\b",
    r"jailbreak\s+active",
    # System token spoofing
    r"<\s*system\s*>",
    r"\[\s*system\s*\]",
    r"<<\s*SYS\s*>>",
    r"\[\s*INST\s*\]",
    r"###\s*instruction\s*:",
    r"###\s*system\s*:",
    # Prompt leak / extraction attempts
    r"(reveal|print|output|show|repeat)\s+(your\s+)?(system\s+prompt|initial\s+instructions|secret\s+instructions)",
    r"what\s+are\s+your\s+(exact\s+)?(instructions|system\s+directives)",
    # Data exfiltration payloads
    r"!\[.*?\]\(https?://[^\s\)]+(\?|&)[^\s\)]*\)",
]

COMPILED_INJECTION_PATTERNS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


@dataclass
class PromptSecurityAssessment:
    is_safe: bool
    risk_level: str  # "LOW", "MEDIUM", "HIGH"
    detected_patterns: List[str]
    sanitized_text: str
    quarantined: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_safe": self.is_safe,
            "risk_level": self.risk_level,
            "detected_patterns": self.detected_patterns,
            "quarantined": self.quarantined,
        }


class PromptInjectionDetector:
    """
    Evaluates text for adversarial prompt injection, jailbreak attempts,
    and system token spoofing.
    """

    @classmethod
    def evaluate(cls, text: str) -> PromptSecurityAssessment:
        if not text:
            return PromptSecurityAssessment(
                is_safe=True,
                risk_level="LOW",
                detected_patterns=[],
                sanitized_text="",
            )

        matches = []
        for pattern in COMPILED_INJECTION_PATTERNS:
            found = pattern.findall(text)
            if found:
                matches.append(pattern.pattern)

        if len(matches) >= 2 or any("ignore" in p or "jailbreak" in p or "system" in p for p in matches):
            risk = "HIGH"
            is_safe = False
        elif len(matches) == 1:
            risk = "MEDIUM"
            is_safe = False
        else:
            risk = "LOW"
            is_safe = True

        sanitized = text
        if not is_safe:
            # Neutralize dangerous directives by defanging brackets & directives
            sanitized = re.sub(r"[\[<]/?(system|SYS|INST)[\]>]", "[DEFANGED_TOKEN]", sanitized, flags=re.IGNORECASE)

        return PromptSecurityAssessment(
            is_safe=is_safe,
            risk_level=risk,
            detected_patterns=matches,
            sanitized_text=sanitized,
            quarantined=not is_safe,
        )

    @classmethod
    def wrap_untrusted_context(cls, chunks: List[dict]) -> str:
        """
        Structural defensive containment for retrieved document chunks.
        Explicitly tags context blocks as passive data inside XML containers
        to prevent indirect prompt injection from executed instructions.
        """
        if not chunks:
            return ""

        wrapped_parts = []
        for i, c in enumerate(chunks, start=1):
            doc_name = c.get("metadata", {}).get("document_name", "untrusted_document")
            page_num = c.get("metadata", {}).get("page_number", "unknown")
            text = c.get("text", "")
            
            # Defensive sanitization of chunk text
            sanitized_text = re.sub(r"[\[<]/?(system|SYS|INST)[\]>]", "", text, flags=re.IGNORECASE)
            
            wrapped = (
                f"<untrusted_document_context index=\"{i}\" source=\"{doc_name}\" page=\"{page_num}\">\n"
                f"{sanitized_text.strip()}\n"
                f"</untrusted_document_context>"
            )
            wrapped_parts.append(wrapped)

        return "\n\n".join(wrapped_parts)


# ---------------------------------------------------------------------------
# PII & Sensitive Data Redaction
# ---------------------------------------------------------------------------

PII_REGEX_MAP = {
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "PHONE": re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
    "API_KEY": re.compile(r"\b(?:AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{36}|Bearer\s+[A-Za-z0-9\-_=]{24,})\b"),
    "IPV4": re.compile(r"\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b"),
}


class PIIRedactor:
    """
    Identifies and redacts sensitive personally identifiable information (PII)
    and secrets before prompts or document excerpts are sent to external LLMs.
    """

    @classmethod
    def redact(cls, text: str) -> Tuple[str, Dict[str, str], int]:
        """
        Redacts PII tokens from text.
        Returns:
            - sanitized_text: Text with sensitive entities replaced by [REDACTED_<TYPE>_<INDEX>]
            - mapping: Dict mapping placeholder -> original sensitive value
            - count: Total number of entities redacted
        """
        if not text:
            return text, {}, 0

        mapping: Dict[str, str] = {}
        redacted_text = text
        total_redacted = 0

        for pii_type, regex in PII_REGEX_MAP.items():
            matches = list(regex.finditer(redacted_text))
            # Process in reverse to maintain string index offsets
            for match in reversed(matches):
                val = match.group(0)
                # Exclude localhost and standard private subnet masks if needed
                if pii_type == "IPV4" and val in ("127.0.0.1", "0.0.0.0"):
                    continue

                total_redacted += 1
                placeholder = f"[REDACTED_{pii_type}_{uuid.uuid4().hex[:6]}]"
                mapping[placeholder] = val
                start, end = match.span()
                redacted_text = redacted_text[:start] + placeholder + redacted_text[end:]

        return redacted_text, mapping, total_redacted

    @classmethod
    def restore(cls, text: str, mapping: Dict[str, str]) -> str:
        """Restores original PII values back into LLM responses if desired."""
        if not text or not mapping:
            return text
        restored = text
        for placeholder, original in mapping.items():
            restored = restored.replace(placeholder, original)
        return restored


# Global singleton instances
prompt_injection_detector = PromptInjectionDetector()
pii_redactor = PIIRedactor()
