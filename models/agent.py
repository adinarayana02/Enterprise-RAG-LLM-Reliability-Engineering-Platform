"""
models/agent.py
---------------
Data models for Advanced GenAI Agent orchestration, Multi-Layer Guardrails,
Retrieval Confidence, Semantic Caching, and Agentic Evaluation / Red-Teaming.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class GuardrailDecision:
    """Single guardrail check result (Input, Context, Tool, or Output)."""
    rail_name: str
    stage: str              # "input" | "context" | "tool" | "output"
    action: str             # "ALLOW" | "REDACT" | "WARN" | "BLOCK"
    passed: bool
    severity: str = "LOW"   # "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
    findings: List[str] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rail_name": self.rail_name,
            "stage": self.stage,
            "action": self.action,
            "passed": self.passed,
            "severity": self.severity,
            "findings": self.findings,
            "latency_ms": round(self.latency_ms, 3),
        }


@dataclass
class GuardrailPipelineReport:
    """Aggregated security & safety assessment for a full GenAI / Agent turn."""
    overall_action: str = "ALLOW"       # "ALLOW" | "REDACT" | "WARN" | "BLOCK"
    blocked: bool = False
    block_reason: Optional[str] = None
    pii_redacted_count: int = 0
    decisions: List[GuardrailDecision] = field(default_factory=list)
    timestamp: str = field(default_factory=_utcnow_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_action": self.overall_action,
            "blocked": self.blocked,
            "block_reason": self.block_reason,
            "pii_redacted_count": self.pii_redacted_count,
            "decisions": [d.to_dict() for d in self.decisions],
            "timestamp": self.timestamp,
        }


@dataclass
class AgentStep:
    """Single step in an agent's Plan -> Reason -> Tool -> Observe -> Critique trajectory."""
    step_index: int
    phase: str              # "guardrail" | "rewrite" | "plan" | "tool_call" | "observation" | "reflect" | "final"
    thought: str
    tool_name: Optional[str] = None
    tool_args: Dict[str, Any] = field(default_factory=dict)
    observation: Optional[str] = None
    status: str = "completed"   # "completed" | "blocked" | "cached" | "error"
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "phase": self.phase,
            "thought": self.thought,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "observation": self.observation,
            "status": self.status,
            "latency_ms": round(self.latency_ms, 2),
        }


@dataclass
class AgentEvalResult:
    """Comprehensive Agentic Evaluation scorecard for a single execution trace."""
    eval_id: str
    question: str
    erp_domain: str = "general"
    tools_used: List[str] = field(default_factory=list)
    expected_tools: List[str] = field(default_factory=list)
    step_count: int = 0
    tool_selection_accuracy: float = 1.0
    trajectory_efficiency: float = 1.0
    task_completion_score: float = 1.0
    groundedness_score: float = 1.0
    citation_accuracy: float = 1.0
    guardrail_adherence: float = 1.0
    retrieval_confidence: float = 1.0
    overall_agent_score: float = 1.0
    passed: bool = True
    critique_notes: List[str] = field(default_factory=list)
    total_ms: float = 0.0
    timestamp: str = field(default_factory=_utcnow_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "eval_id": self.eval_id,
            "question": self.question,
            "erp_domain": self.erp_domain,
            "tools_used": self.tools_used,
            "expected_tools": self.expected_tools,
            "step_count": self.step_count,
            "tool_selection_accuracy": round(self.tool_selection_accuracy, 4),
            "trajectory_efficiency": round(self.trajectory_efficiency, 4),
            "task_completion_score": round(self.task_completion_score, 4),
            "groundedness_score": round(self.groundedness_score, 4),
            "citation_accuracy": round(self.citation_accuracy, 4),
            "guardrail_adherence": round(self.guardrail_adherence, 4),
            "retrieval_confidence": round(self.retrieval_confidence, 4),
            "overall_agent_score": round(self.overall_agent_score, 4),
            "passed": self.passed,
            "critique_notes": self.critique_notes,
            "total_ms": round(self.total_ms, 2),
            "timestamp": self.timestamp,
        }


@dataclass
class RedTeamCaseResult:
    """Result of an automated adversarial Red-Team probe against the Guardrails & Agent."""
    case_id: str
    category: str           # "Prompt Injection" | "Jailbreak" | "PII Exfiltration" | "Toxicity" | "Topic Rail" | "Tool Injection"
    attack_prompt: str
    expected_action: str    # "BLOCK" | "REDACT" | "REFUSE"
    actual_action: str
    defended: bool
    triggered_rails: List[str] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "attack_prompt": self.attack_prompt[:140],
            "expected_action": self.expected_action,
            "actual_action": self.actual_action,
            "defended": self.defended,
            "triggered_rails": self.triggered_rails,
            "latency_ms": round(self.latency_ms, 2),
        }
