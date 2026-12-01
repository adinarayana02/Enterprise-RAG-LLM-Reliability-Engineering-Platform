/**
 * guardrails.js
 * -------------
 * Controls the "AI Guardrails Center" view:
 *   - 6-layer policy configuration switches
 *   - Guardrail statistics & recent blocked/redacted event audit stream
 *   - Interactive Guardrails Sandbox Inspector (input/output validation)
 */

window.GuardrailsModule = (() => {
  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  const POLICY_KEYS = [
    { key: "prompt_injection_shield", label: "Prompt Injection & Jailbreak Shield" },
    { key: "strict_block_on_injection", label: "Strict Block on Adversarial Directives" },
    { key: "pii_dlp_enabled", label: "PII & Secrets DLP Redaction (Email, SSN, Keys)" },
    { key: "toxicity_filter_enabled", label: "Toxicity, Hate & Cyberattack Harm Rail" },
    { key: "topic_scope_rails_enabled", label: "Enterprise Topic & Fraud Scope Rails" },
    { key: "tool_rbac_guardrail_enabled", label: "Tool RBAC & AST Argument Guardrail" },
    { key: "hallucination_gate_enabled", label: "Output Hallucination & Faithfulness Gate" },
  ];

  async function refresh() {
    try {
      const res = await Api.getGuardrailsStatus();
      const data = res.data || {};
      const stats = data.stats || {};
      const cfg = data.config || {};

      const set = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.textContent = v;
      };
      set("guardTotalChecks", stats.total_checks ?? 0);
      set("guardBlockedCount", stats.blocked ?? 0);
      set("guardRedactedCount", stats.redacted ?? 0);
      set("guardWarnedCount", stats.warned ?? 0);

      // Render policy switches
      const policyBox = document.getElementById("guardrailPoliciesList");
      if (policyBox) {
        policyBox.innerHTML = POLICY_KEYS.map(
          (p) => `
          <label style="display:flex; justify-content:space-between; align-items:center; padding:8px 10px; border:1px solid var(--color-border); border-radius:8px; background:var(--color-surface-alt); cursor:pointer; font-size:12px; font-weight:600;">
            <span>${p.label}</span>
            <input type="checkbox" class="guard-policy-toggle" data-key="${p.key}" ${cfg[p.key] ? "checked" : ""}>
          </label>
        `
        ).join("");

        policyBox.querySelectorAll(".guard-policy-toggle").forEach((chk) => {
          chk.addEventListener("change", async (e) => {
            const key = e.target.getAttribute("data-key");
            try {
              await Api.updateGuardrailsConfig({ [key]: e.target.checked });
              Toast.success("Guardrail policy updated.");
              refresh();
            } catch (err) {
              Toast.error(err.message || "Failed to update policy.");
            }
          });
        });
      }

      // Render events table
      const body = document.getElementById("guardrailEventsBody");
      const events = data.recent_events || [];
      if (body) {
        if (!events.length) {
          body.innerHTML = '<tr><td colspan="5" style="padding:14px; text-align:center; color:var(--color-text-muted);">No guardrail triggers recorded yet.</td></tr>';
        } else {
          body.innerHTML = events
            .map((ev) => {
              const cls = ev.action === "BLOCK" ? "pill-danger" : ev.action === "REDACT" ? "pill-accent" : "pill-warning";
              return `
              <tr style="border-bottom:1px solid var(--color-border);">
                <td style="padding:8px;">${escapeHtml(ev.stage)}</td>
                <td style="padding:8px;"><code>${escapeHtml(ev.rail)}</code></td>
                <td style="padding:8px;"><span class="pill ${cls}">${escapeHtml(ev.action)}</span></td>
                <td style="padding:8px;">${escapeHtml((ev.findings || []).join("; ") || "-")}</td>
                <td style="padding:8px; max-width:200px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${escapeHtml(ev.preview || "")}</td>
              </tr>
            `;
            })
            .join("");
        }
      }
    } catch (err) {
      // non-fatal
    }
  }

  async function runSandboxTest() {
    const input = document.getElementById("guardrailSandboxInput");
    const stage = document.getElementById("guardrailSandboxStage")?.value || "input";
    const resultBox = document.getElementById("guardrailSandboxResult");
    const text = (input?.value || "").trim();
    if (!text) {
      Toast.warning("Enter sample text to inspect.");
      return;
    }
    try {
      const checkFn = Api.checkGuardrailsSandbox || Api.checkGuardrail || Api.checkGuardrails;
      const res = await checkFn.call(Api, text, stage);
      const { sanitized_text, report } = res.data;
      if (resultBox) {
        resultBox.innerHTML = `
          <div style="display:flex; gap:8px; align-items:center; margin-bottom:8px;">
            <span class="pill ${report.blocked ? "pill-danger" : report.overall_action === "REDACT" ? "pill-accent" : "pill-success"}">
              Overall: ${escapeHtml(report.overall_action)}
            </span>
            <span style="font-size:12px; color:var(--color-text-muted);">PII Redacted: <strong>${report.pii_redacted_count}</strong></span>
          </div>
          ${report.block_reason ? `<div style="font-size:12px; color:var(--color-danger); margin-bottom:6px;">${escapeHtml(report.block_reason)}</div>` : ""}
          <div style="font-size:11px; color:var(--color-text-muted); margin-bottom:6px;">Sanitized Output: <code>${escapeHtml(sanitized_text)}</code></div>
          <div style="display:flex; flex-wrap:wrap; gap:6px;">
            ${(report.decisions || [])
              .map(
                (d) => `<span class="pill ${d.passed ? "pill-success" : "pill-danger"}" style="font-size:10px;">${escapeHtml(d.rail_name)}: ${escapeHtml(d.action)}</span>`
              )
              .join("")}
          </div>
        `;
      }
      refresh();
    } catch (err) {
      Toast.error(err.message || "Guardrail check failed.");
    }
  }

  function init() {
    document.getElementById("btnTestGuardrails")?.addEventListener("click", runSandboxTest);
    refresh();
  }

  return { init, refresh };
})();

document.addEventListener("DOMContentLoaded", window.GuardrailsModule.init);
