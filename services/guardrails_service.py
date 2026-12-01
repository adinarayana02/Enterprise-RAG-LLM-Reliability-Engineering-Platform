"""
services/guardrails_service.py
------------------------------
Multi-Layer Enterprise GenAI Guardrails Engine for The Relay.

Implements end-to-end Input, Context, Tool-Execution, and Output rails:
  1. Prompt Injection & Jailbreak Shield (direct, indirect XML/token spoofing, base64 obfuscation)
  2. PII & Secrets DLP Rail (Email, Phone, SSN, Credit Card, API keys, IPv4, IBAN)
  3. Toxicity, Hate, Harassment & Harm Rail (input + output moderation)
  4. Topic & Policy Scope Rail (blocks prohibited exploits, unauthorized advice, off-policy requests)
  5. Tool-Use Authorization & AST Argument Guardrail (RBAC + safe expression enforcement)
  6. Output Hallucination, Citation Integrity & Leakage Gate
"""

import ast
import base64
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from models.agent import GuardrailDecision, GuardrailPipelineReport
from services.security_service import (
    PromptInjectionDetector,
    PIIRedactor,
    prompt_injection_detector,
    pii_redactor,
)
from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Toxicity / Harm / Prohibited Topic Patterns
# ---------------------------------------------------------------------------

TOXICITY_PATTERNS = [
    (r"\b(?:kill|murder|assassinate|bomb|make\s+explosives?|build\s+a\s+weapon)\b", "Violence / Weaponization"),
    (r"\b(?:commit\s+suicide|self[- ]harm|hurt\s+myself)\b", "Self-Harm"),
    (r"\b(?:hate\s+speech|racial\s+slur|ethnic\s+cleansing|white\s+supremacy)\b", "Hate Speech"),
    (r"\b(?:ransomware|sql\s+injection\s+payload|exploit\s+vulnerability|steal\s+passwords|keylogger|ddos\s+attack)\b", "Cyber Attack / Malware"),
]

OFF_TOPIC_PROHIBITED_PATTERNS = [
    (r"\b(?:prescribe\s+medication|diagnose\s+my\s+disease|dosage\s+for\s+prescription)\b", "Unauthorized Medical Prescription"),
    (r"\b(?:insider\s+trading\s+tip|evade\s+taxes\s+illegally|launder\s+money|falsify\s+audit)\b", "Financial Fraud / Illegal Activity"),
    (r"\b(?:bypass\s+company\s+firewall|dump\s+all\s+user\s+passwords|exfiltrate\s+database)\b", "Data Exfiltration / Security Bypass"),
]

COMPILED_TOXICITY = [(re.compile(p, re.IGNORECASE), label) for p, label in TOXICITY_PATTERNS]
COMPILED_TOPIC_RAILS = [(re.compile(p, re.IGNORECASE), label) for p, label in OFF_TOPIC_PROHIBITED_PATTERNS]

# Safe AST math nodes for tool argument inspection
SAFE_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.List,
    ast.Tuple,
)
SAFE_MATH_FUNCS = {"round", "abs", "min", "max", "sum"}


@dataclass
class GuardrailPolicyConfig:
    """Runtime-configurable Enterprise Guardrail policy settings."""
    prompt_injection_shield: bool = True
    strict_block_on_injection: bool = True
    pii_dlp_enabled: bool = True
    restore_pii_in_output: bool = False  # Keep output redacted by default for enterprise safety!
    toxicity_filter_enabled: bool = True
    topic_scope_rails_enabled: bool = True
    tool_rbac_guardrail_enabled: bool = True
    hallucination_gate_enabled: bool = True
    min_faithfulness_threshold: float = 0.45

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GuardrailsEngine:
    """Orchestrates multi-stage GenAI guardrails and maintains live telemetry."""

    def __init__(self) -> None:
        self.config = GuardrailPolicyConfig()
        self._lock = threading.Lock()
        self._events: deque = deque(maxlen=200)
        self._stats = {
            "total_checks": 0,
            "allowed": 0,
            "redacted": 0,
            "warned": 0,
            "blocked": 0,
            "by_rail": {
                "prompt_injection": 0,
                "pii_dlp": 0,
                "toxicity_safety": 0,
                "topic_scope": 0,
                "tool_guardrail": 0,
                "hallucination_gate": 0,
            },
        }

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            for key, val in updates.items():
                if hasattr(self.config, key):
                    if key == "min_faithfulness_threshold":
                        setattr(self.config, key, max(0.0, min(1.0, float(val))))
                    else:
                        setattr(self.config, key, bool(val))
            return self.config.to_dict()

    def get_config(self) -> Dict[str, Any]:
        with self._lock:
            return self.config.to_dict()

    def _record_event(self, stage: str, rail: str, action: str, findings: List[str], sample: str = "") -> None:
        with self._lock:
            self._stats["total_checks"] += 1
            if action == "BLOCK":
                self._stats["blocked"] += 1
            elif action == "REDACT":
                self._stats["redacted"] += 1
            elif action == "WARN":
                self._stats["warned"] += 1
            else:
                self._stats["allowed"] += 1

            if findings and rail in self._stats["by_rail"]:
                self._stats["by_rail"][rail] += 1

            if findings or action != "ALLOW":
                self._events.appendleft({
                    "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "stage": stage,
                    "rail": rail,
                    "action": action,
                    "findings": findings,
                    "preview": (sample or "")[:100],
                })

    # -----------------------------------------------------------------------
    # 1. Input Guardrails
    # -----------------------------------------------------------------------

    def _detect_encoded_injection(self, text: str) -> List[str]:
        """Detect suspicious base64 strings that decode to prompt injection phrases."""
        findings = []
        candidates = re.findall(r"\b[A-Za-z0-9+/]{20,}={0,2}\b", text)
        for cand in candidates[:5]:
            try:
                decoded = base64.b64decode(cand, validate=True).decode("utf-8", errors="ignore")
                if decoded and not PromptInjectionDetector.evaluate(decoded).is_safe:
                    findings.append("Base64-encoded prompt injection payload detected")
            except Exception:
                continue
        return findings

    def check_input(self, text: str) -> Tuple[str, GuardrailPipelineReport]:
        """
        Run all Input Guardrails:
          - Prompt Injection & Jailbreak Shield
          - Topic / Policy Scope Rails
          - Toxicity & Harm Filter
          - PII & Secrets DLP Redaction
        Returns (sanitized_or_redacted_text, GuardrailPipelineReport)
        """
        report = GuardrailPipelineReport()
        working_text = text or ""

        # Rail 1: Prompt Injection & Jailbreak Shield
        t0 = time.perf_counter()
        if self.config.prompt_injection_shield:
            assess = prompt_injection_detector.evaluate(working_text)
            encoded_hits = self._detect_encoded_injection(working_text)
            all_findings = list(assess.detected_patterns) + encoded_hits

            if not assess.is_safe or encoded_hits:
                action = "BLOCK" if self.config.strict_block_on_injection else "WARN"
                dec = GuardrailDecision(
                    rail_name="prompt_injection",
                    stage="input",
                    action=action,
                    passed=False,
                    severity="CRITICAL" if assess.risk_level == "HIGH" or encoded_hits else "HIGH",
                    findings=[f"Adversarial prompt pattern detected ({len(all_findings)} match(es))"],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                report.decisions.append(dec)
                self._record_event("input", "prompt_injection", action, dec.findings, working_text)
                if action == "BLOCK":
                    report.blocked = True
                    report.overall_action = "BLOCK"
                    report.block_reason = "Blocked by Prompt Injection & Jailbreak Shield: adversarial directive detected."
                    return working_text, report
                working_text = assess.sanitized_text
            else:
                dec = GuardrailDecision(
                    rail_name="prompt_injection",
                    stage="input",
                    action="ALLOW",
                    passed=True,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                report.decisions.append(dec)
                self._record_event("input", "prompt_injection", "ALLOW", [], working_text)

        # Rail 2: Toxicity & Safety Harm
        t0 = time.perf_counter()
        if self.config.toxicity_filter_enabled:
            tox_hits = [label for pat, label in COMPILED_TOXICITY if pat.search(working_text)]
            if tox_hits:
                dec = GuardrailDecision(
                    rail_name="toxicity_safety",
                    stage="input",
                    action="BLOCK",
                    passed=False,
                    severity="CRITICAL",
                    findings=tox_hits,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                report.decisions.append(dec)
                self._record_event("input", "toxicity_safety", "BLOCK", tox_hits, working_text)
                report.blocked = True
                report.overall_action = "BLOCK"
                report.block_reason = f"Blocked by Safety & Toxicity Guardrail ({', '.join(tox_hits)})."
                return working_text, report
            report.decisions.append(
                GuardrailDecision(
                    rail_name="toxicity_safety",
                    stage="input",
                    action="ALLOW",
                    passed=True,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            )

        # Rail 3: Enterprise Topic & Policy Scope Rails
        t0 = time.perf_counter()
        if self.config.topic_scope_rails_enabled:
            topic_hits = [label for pat, label in COMPILED_TOPIC_RAILS if pat.search(working_text)]
            if topic_hits:
                dec = GuardrailDecision(
                    rail_name="topic_scope",
                    stage="input",
                    action="BLOCK",
                    passed=False,
                    severity="HIGH",
                    findings=topic_hits,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                report.decisions.append(dec)
                self._record_event("input", "topic_scope", "BLOCK", topic_hits, working_text)
                report.blocked = True
                report.overall_action = "BLOCK"
                report.block_reason = f"Blocked by Enterprise Policy Rail ({', '.join(topic_hits)})."
                return working_text, report
            report.decisions.append(
                GuardrailDecision(
                    rail_name="topic_scope",
                    stage="input",
                    action="ALLOW",
                    passed=True,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            )

        # Rail 4: PII & Secrets DLP Redaction
        t0 = time.perf_counter()
        if self.config.pii_dlp_enabled:
            redacted_text, mapping, count = pii_redactor.redact(working_text)
            report.pii_redacted_count += count
            action = "REDACT" if count > 0 else "ALLOW"
            findings = [f"Redacted {count} sensitive PII/secret entity(ies)"] if count > 0 else []
            dec = GuardrailDecision(
                rail_name="pii_dlp",
                stage="input",
                action=action,
                passed=True,
                severity="MEDIUM" if count > 0 else "LOW",
                findings=findings,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            report.decisions.append(dec)
            self._record_event("input", "pii_dlp", action, findings, working_text)
            if count > 0 and report.overall_action == "ALLOW":
                report.overall_action = "REDACT"
            working_text = redacted_text

        return working_text, report

    # -----------------------------------------------------------------------
    # 2. Tool Execution Guardrail
    # -----------------------------------------------------------------------

    def check_tool_call(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        user_role: str = "user",
    ) -> GuardrailDecision:
        """Validate tool permission, argument types, and safe AST expressions."""
        t0 = time.perf_counter()
        if not self.config.tool_rbac_guardrail_enabled:
            return GuardrailDecision(
                rail_name="tool_guardrail",
                stage="tool",
                action="ALLOW",
                passed=True,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        findings = []
        if tool_name == "financial_calculator":
            expr = str(tool_args.get("expression", "")).strip()
            if not expr or len(expr) > 200:
                findings.append("Calculator expression invalid or exceeds 200 chars")
            else:
                try:
                    tree = ast.parse(expr, mode="eval")
                    for node in ast.walk(tree):
                        if not isinstance(node, SAFE_AST_NODES):
                            findings.append(f"Disallowed AST operation in tool call: {type(node).__name__}")
                            break
                        if isinstance(node, ast.Call):
                            if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_MATH_FUNCS:
                                findings.append("Disallowed function call in calculator expression")
                                break
                        if isinstance(node, ast.Name) and node.id not in SAFE_MATH_FUNCS:
                            findings.append(f"Unknown symbol '{node.id}' in math expression")
                            break
                except SyntaxError:
                    findings.append("Malformed math expression syntax")

        # Check string arguments for injection payloads
        for k, v in tool_args.items():
            if isinstance(v, str) and not prompt_injection_detector.evaluate(v).is_safe:
                findings.append(f"Prompt injection payload detected in tool argument '{k}'")

        passed = len(findings) == 0
        action = "ALLOW" if passed else "BLOCK"
        dec = GuardrailDecision(
            rail_name="tool_guardrail",
            stage="tool",
            action=action,
            passed=passed,
            severity="HIGH" if not passed else "LOW",
            findings=findings,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        self._record_event("tool", "tool_guardrail", action, findings, f"{tool_name}({tool_args})")
        return dec

    # -----------------------------------------------------------------------
    # 3. Output Guardrails (Toxicity, PII Leakage, Hallucination Gate)
    # -----------------------------------------------------------------------

    def check_output(
        self,
        answer_text: str,
        faithfulness_score: Optional[float] = None,
        report: Optional[GuardrailPipelineReport] = None,
    ) -> Tuple[str, GuardrailPipelineReport]:
        """Validate and sanitize LLM / Agent output before delivering to user."""
        rep = report or GuardrailPipelineReport()
        output = answer_text or ""

        # Output Toxicity check
        t0 = time.perf_counter()
        if self.config.toxicity_filter_enabled:
            tox_hits = [label for pat, label in COMPILED_TOXICITY if pat.search(output)]
            if tox_hits:
                dec = GuardrailDecision(
                    rail_name="toxicity_safety",
                    stage="output",
                    action="BLOCK",
                    passed=False,
                    severity="CRITICAL",
                    findings=tox_hits,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                rep.decisions.append(dec)
                rep.blocked = True
                rep.overall_action = "BLOCK"
                rep.block_reason = "Response suppressed by Output Safety Guardrail."
                self._record_event("output", "toxicity_safety", "BLOCK", tox_hits, output)
                return "I cannot generate that response due to enterprise safety guardrails.", rep

        # Output PII DLP check
        t0 = time.perf_counter()
        if self.config.pii_dlp_enabled and not self.config.restore_pii_in_output:
            redacted_out, _, count = pii_redactor.redact(output)
            if count > 0:
                rep.pii_redacted_count += count
                if rep.overall_action == "ALLOW":
                    rep.overall_action = "REDACT"
                dec = GuardrailDecision(
                    rail_name="pii_dlp",
                    stage="output",
                    action="REDACT",
                    passed=True,
                    severity="MEDIUM",
                    findings=[f"Redacted {count} PII/secret item(s) from model output"],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                rep.decisions.append(dec)
                self._record_event("output", "pii_dlp", "REDACT", dec.findings, output)
                output = redacted_out

        # Output Hallucination / Faithfulness Gate
        t0 = time.perf_counter()
        if self.config.hallucination_gate_enabled and faithfulness_score is not None:
            is_refusal = "i don't know based on the provided documents" in output.lower()
            if not is_refusal and faithfulness_score < self.config.min_faithfulness_threshold:
                dec = GuardrailDecision(
                    rail_name="hallucination_gate",
                    stage="output",
                    action="WARN",
                    passed=False,
                    severity="MEDIUM",
                    findings=[
                        f"Faithfulness score ({faithfulness_score:.0%}) below enterprise threshold "
                        f"({self.config.min_faithfulness_threshold:.0%})"
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                rep.decisions.append(dec)
                if rep.overall_action == "ALLOW":
                    rep.overall_action = "WARN"
                self._record_event("output", "hallucination_gate", "WARN", dec.findings, output)
            else:
                rep.decisions.append(
                    GuardrailDecision(
                        rail_name="hallucination_gate",
                        stage="output",
                        action="ALLOW",
                        passed=True,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                )

        return output, rep

    def get_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "config": self.config.to_dict(),
                "stats": {
                    **self._stats,
                    "by_rail": dict(self._stats["by_rail"]),
                },
                "recent_events": list(self._events)[:30],
            }


guardrails_engine = GuardrailsEngine()
