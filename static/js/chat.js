/**
 * chat.js
 * -------
 * Chat window logic with Real-Time Production RAG Evaluation:
 *   - Sending questions and handling session history
 *   - Rendering assistant responses with source citations and retrieved chunks
 *   - Live RAG Evaluation pill (Faithfulness, Relevance, Citation Accuracy, Answer Grade)
 *   - Interactive Claim Grounding and Citation Verification Drawer
 */

const ChatModule = (() => {
  const SESSION_KEY = "relay_session_id";

  function getSessionId() {
    let id = sessionStorage.getItem(SESSION_KEY);
    if (!id) {
      id = "sess_" + Math.random().toString(36).slice(2, 12);
      sessionStorage.setItem(SESSION_KEY, id);
    }
    return id;
  }

  function scrollToBottom(container) {
    container.scrollTop = container.scrollHeight;
  }

  function renderEvaluationBadge(evalData) {
    if (!evalData) return null;

    const wrap = document.createElement("div");
    wrap.className = "eval-badge-wrapper";
    wrap.style.cssText = "margin-top: 10px; padding-top: 8px; border-top: 1px dashed var(--color-border); font-size: 11px;";

    // Grade pill
    let gradePill = '<span class="pill pill-muted">Evaluated</span>';
    if (evalData.answer_grade === "CORRECT_AND_CITED") {
      gradePill = '<span class="pill pill-success" style="font-weight:700;">&#10004; Grounded &amp; Cited</span>';
    } else if (evalData.answer_grade === "CORRECT_REFUSAL") {
      gradePill = '<span class="pill pill-accent" style="font-weight:700;">&#128737; Correct Refusal</span>';
    } else if (evalData.answer_grade === "INCORRECT_REFUSAL") {
      gradePill = '<span class="pill pill-warning" style="font-weight:700;">&#9888; Incorrect Refusal</span>';
    } else {
      gradePill = '<span class="pill pill-danger" style="font-weight:700;">&#9888; Hallucination Risk</span>';
    }

    const faithPct = (evalData.faithfulness_score * 100).toFixed(0);
    const relPct = (evalData.context_relevance_score * 100).toFixed(0);
    const citePct = (evalData.citation_accuracy * 100).toFixed(0);
    const latMs = evalData.total_ms ? evalData.total_ms.toFixed(0) : "0";

    const evalId = "eval_inspect_" + Math.random().toString(36).slice(2, 9);

    wrap.innerHTML = `
      <div style="display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin-bottom:6px;">
        ${gradePill}
        <span class="pill" style="background:var(--color-surface-alt); border:1px solid var(--color-border);">Faithfulness: <strong>${faithPct}%</strong></span>
        <span class="pill" style="background:var(--color-surface-alt); border:1px solid var(--color-border);">Relevance: <strong>${relPct}%</strong></span>
        <span class="pill" style="background:var(--color-surface-alt); border:1px solid var(--color-border);">Citations: <strong>${citePct}%</strong></span>
        <span class="pill" style="background:var(--color-surface-alt); border:1px solid var(--color-border);">${latMs}ms</span>
        <button type="button" class="btn-inspect-eval" data-target="${evalId}" style="background:none; border:none; color:var(--color-primary); cursor:pointer; font-size:11px; font-weight:600; text-decoration:underline; padding:0;">
          Inspect Claims &#9662;
        </button>
      </div>

      <div id="${evalId}" class="eval-inspect-drawer" style="display:none; background:var(--color-surface-alt); padding:8px 10px; border-radius:6px; margin-top:6px; border:1px solid var(--color-border);">
        <div style="font-weight:700; color:var(--color-text-muted); margin-bottom:4px; font-size:10px; text-transform:uppercase;">Sentence-Level Grounding Analysis</div>
        <div class="claims-list" style="display:flex; flex-direction:column; gap:4px; margin-bottom:6px;">
          ${(evalData.claims_analysis && evalData.claims_analysis.length)
            ? evalData.claims_analysis.map(c => `
                <div style="display:flex; align-items:flex-start; gap:4px; font-size:11px;">
                  <span>${c.is_grounded ? '&#9989;' : '&#10060;'}</span>
                  <div style="flex:1;">
                    <span>${c.claim_text}</span>
                    ${c.supporting_chunk_id ? `<span style="font-size:10px; color:var(--color-text-muted); margin-left:4px;">(supported by ${c.supporting_chunk_id})</span>` : ''}
                  </div>
                </div>
              `).join('')
            : '<div style="font-size:11px; color:var(--color-text-muted);">No separate claims detected.</div>'
          }
        </div>
        <div style="font-size:10px; color:var(--color-text-muted); border-top:1px solid var(--color-border); padding-top:4px;">
          Provider: <strong>${evalData.provider || 'Gemini'}</strong> &middot; Preset: <strong>${evalData.retrieval_setting || 'Balanced'}</strong> &middot; Retries: <strong>${evalData.retries || 0}</strong>
        </div>
      </div>
    `;

    // Hook up drawer toggle
    const toggleBtn = wrap.querySelector(".btn-inspect-eval");
    const drawer = wrap.querySelector(`#${evalId}`);
    if (toggleBtn && drawer) {
      toggleBtn.addEventListener("click", () => {
        const isHidden = drawer.style.display === "none";
        drawer.style.display = isHidden ? "block" : "none";
        toggleBtn.innerHTML = isHidden ? "Hide Claims &#9652;" : "Inspect Claims &#9662;";
      });
    }

    return wrap;
  }

  function renderMessage(container, role, content, citations = [], evaluation = null, erpMeta = null) {
    const emptyState = document.getElementById("chatEmptyState");
    if (emptyState) emptyState.remove();

    const row = document.createElement("div");
    row.className = `msg-row ${role}`;

    const avatar = document.createElement("div");
    avatar.className = `msg-avatar ${role}`;
    avatar.textContent = role === "user" ? "You" : "AI";

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";

    // ERP Domain & Tenant Security Header for AI responses
    if (role === "assistant" && erpMeta && erpMeta.domain) {
      const domainIcons = {
        finance: "💼",
        hr: "👥",
        supply_chain: "📦",
        operations: "⚙️",
        sales: "🤝",
        legal: "⚖️",
        general: "🏛️",
      };
      const domainLabels = {
        finance: "Finance & Accounting",
        hr: "HR & Talent",
        supply_chain: "Supply Chain (SCM)",
        operations: "Operations & Mfg",
        sales: "Sales & CRM",
        legal: "Legal & Risk",
        general: "Corporate & General",
      };
      const icon = domainIcons[erpMeta.domain] || "🌐";
      const domainLabel = domainLabels[erpMeta.domain] || erpMeta.domain.toUpperCase();
      const badgeClass = `pill-erp-${erpMeta.domain.replace('_', '-')}`;

      const metaHeader = document.createElement("div");
      metaHeader.style.cssText = "display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin-bottom:8px;";
      metaHeader.innerHTML = `
        <span class="pill-erp ${badgeClass}">${icon} ${domainLabel} RAG</span>
        <span class="pill pill-success" style="font-size:10px;">🔒 Tenant Isolated</span>
        ${erpMeta.pii_redacted ? '<span class="pill pill-accent" style="font-size:10px;">🛡️ PII Guard Active</span>' : ''}
        ${erpMeta.confidence ? `<span class="pill pill-muted" style="font-size:10px;">🎯 Confidence: ${erpMeta.confidence.band} (${(erpMeta.confidence.score * 100).toFixed(0)}%)</span>` : ''}
        ${erpMeta.cache_hit ? '<span class="pill pill-accent" style="font-size:10px;">⚡ Semantic Cache</span>' : ''}
        ${erpMeta.guardAction ? `<span class="pill ${erpMeta.guardAction === 'BLOCK' ? 'pill-danger' : 'pill-success'}" style="font-size:10px;">🛡️ Guard: ${erpMeta.guardAction}</span>` : ''}
      `;
      bubble.appendChild(metaHeader);
    }
    
    // Main text
    const textNode = document.createElement("div");
    textNode.innerText = content;
    bubble.appendChild(textNode);

    // Citations
    if (citations && citations.length) {
      const box = document.createElement("div");
      box.className = "citations-box";
      citations.forEach((c, i) => {
        const chip = document.createElement("div");
        chip.className = "citation-chip";
        const pageStr = c.page_number ? `, page ${c.page_number}` : "";
        const erpStr = c.erp_domain ? ` · [${c.erp_domain.toUpperCase()}]` : "";
        chip.innerHTML = `<span class="num">[${i + 1}]</span><span>${c.document_name}${pageStr} — chunk ${c.chunk_id}${erpStr}</span>`;
        box.appendChild(chip);
      });
      bubble.appendChild(box);
    }

    // Real-Time Evaluation Badge
    if (evaluation) {
      const evalBadge = renderEvaluationBadge(evaluation);
      if (evalBadge) bubble.appendChild(evalBadge);
    }

    row.appendChild(avatar);
    row.appendChild(bubble);
    container.appendChild(row);
    scrollToBottom(container);
    return row;
  }

  function renderTyping(container) {
    const row = document.createElement("div");
    row.className = "msg-row assistant";
    row.id = "typingRow";
    row.innerHTML = `
      <div class="msg-avatar assistant">AI</div>
      <div class="msg-bubble typing-dots"><span></span><span></span><span></span></div>
    `;
    container.appendChild(row);
    scrollToBottom(container);
  }

  function removeTyping() {
    const row = document.getElementById("typingRow");
    if (row) row.remove();
  }

  async function sendMessage(question, overrideDomain = null) {
    const container = document.getElementById("chatMessages");
    const filterSelect = document.getElementById("documentFilter");
    const erpSelect = document.getElementById("chatErpDomain");
    const agentModeToggle = document.getElementById("chatAgentMode");
    const documentFilter = filterSelect ? filterSelect.value : "";
    const erpDomain = overrideDomain !== null ? overrideDomain : (erpSelect ? erpSelect.value : "");
    const agentMode = agentModeToggle ? agentModeToggle.checked : false;

    renderMessage(container, "user", question);
    renderTyping(container);

    const sendBtn = document.getElementById("sendBtn");
    if (sendBtn) sendBtn.disabled = true;

    try {
      const res = await Api.askQuestion(question, getSessionId(), documentFilter, erpDomain, agentMode);
      removeTyping();
      const {
        answer,
        citations,
        retrieved_chunks,
        evaluation,
        erp_domain,
        security,
        trajectory,
        retrieval_confidence,
        cache_hit,
        guardrails,
      } = res.data;

      const guardObj = guardrails || security?.guardrails;
      const piiCount = guardObj ? guardObj.pii_redacted_count : (security?.pii_redacted_count || 0);
      const erpMeta = erp_domain ? {
        domain: erp_domain,
        pii_redacted: piiCount > 0,
        confidence: retrieval_confidence || null,
        cache_hit: Boolean(cache_hit),
        guardAction: guardObj ? guardObj.overall_action : null,
      } : null;

      const row = renderMessage(container, "assistant", answer, citations, evaluation, erpMeta);

      if (trajectory && trajectory.length) {
        const trajBox = document.createElement("details");
        trajBox.style.cssText = "margin-top:8px; font-size:11px; border:1px solid var(--color-border); border-radius:6px; padding:6px 10px; background:var(--color-surface-alt);";
        trajBox.innerHTML = `
          <summary style="cursor:pointer; font-weight:700; color:var(--color-primary);">🤖 Agent Trajectory (${trajectory.length} steps)</summary>
          <div style="margin-top:6px; display:flex; flex-direction:column; gap:4px;">
            ${trajectory.map(s => `<div><strong>[${s.step_index}. ${s.phase.toUpperCase()}]</strong> ${s.tool_name ? `<code>${s.tool_name}</code> &middot; ` : ''}${s.observation || s.thought}</div>`).join('')}
          </div>
        `;
        row.querySelector(".msg-bubble").appendChild(trajBox);
      }

      if (retrieved_chunks && retrieved_chunks.length) {
        const chunksBox = document.createElement("div");
        chunksBox.className = "retrieved-chunks";
        chunksBox.innerHTML = `<div style="font-size:11px; font-weight:700; text-transform:uppercase; color:var(--color-text-muted); margin-bottom:6px;">Retrieved chunks</div>`;
        retrieved_chunks.forEach((c) => {
          const card = document.createElement("div");
          card.className = "chunk-card";
          const pageStr = c.page_number ? ` · page ${c.page_number}` : "";
          const erpStr = c.erp_domain ? ` · [${c.erp_domain.toUpperCase()}]` : "";
          card.innerHTML = `<strong>${c.document_name}</strong>${pageStr}${erpStr} · similarity ${c.similarity}<br>${c.text}`;
          chunksBox.appendChild(card);
        });
        row.querySelector(".msg-bubble").appendChild(chunksBox);
      }

      scrollToBottom(container);
      document.dispatchEvent(new CustomEvent("usage:changed"));
      document.dispatchEvent(new CustomEvent("eval:changed"));
    } catch (err) {
      removeTyping();
      renderMessage(container, "assistant", `⚠️ ${err.message}`);
      Toast.error(err.message || "Something went wrong.");
    } finally {
      if (sendBtn) sendBtn.disabled = false;
    }
  }

  function renderSuggestedPrompts() {
    const box = document.getElementById("suggestedQuestionsBox");
    if (!box) return;

    const samplePrompts = [
      { text: "💼 Q3 Budget & Margin Variance", prompt: "What are the Q3 operating margin and budget variances?", domain: "finance" },
      { text: "👥 Parental Leave & Benefits", prompt: "What is the company parental leave and benefits policy?", domain: "hr" },
      { text: "📦 Vendor Delivery SLA Penalties", prompt: "What are the delivery SLA penalties in the supplier agreements?", domain: "supply_chain" },
      { text: "⚙️ ISO 9001 QA Inspection SOP", prompt: "Explain the ISO 9001 QA inspection and calibration procedure.", domain: "operations" },
      { text: "🤝 MSA Liability Limits", prompt: "What are the liability limits and indemnification terms in the MSA?", domain: "sales" },
      { text: "⚖️ SOC 2 Data Retention Policy", prompt: "What is the mandatory data retention and encryption policy under SOC 2?", domain: "legal" },
    ];

    box.innerHTML = "";
    samplePrompts.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "suggested-q-btn";
      btn.textContent = item.text;
      btn.addEventListener("click", () => {
        const erpSelect = document.getElementById("chatErpDomain");
        if (erpSelect) erpSelect.value = item.domain;
        sendMessage(item.prompt, item.domain);
      });
      box.appendChild(btn);
    });
  }

  function init() {
    renderSuggestedPrompts();
    const input = document.getElementById("chatInput");
    const sendBtn = document.getElementById("sendBtn");
    const clearBtn = document.getElementById("clearChatBtn");
    const exportBtn = document.getElementById("exportChatBtn");

    if (sendBtn && input) {
      const submit = () => {
        const value = input.value.trim();
        if (!value) return;
        input.value = "";
        sendMessage(value);
      };
      sendBtn.addEventListener("click", submit);
      input.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          submit();
        }
      });
    }

    if (clearBtn) {
      clearBtn.addEventListener("click", async () => {
        try {
          await Api.clearChat(getSessionId());
          const container = document.getElementById("chatMessages");
          container.innerHTML = '<div class="empty-state" id="chatEmptyState">Ask a question about your uploaded documents to get started. Real-time RAG evaluation will be computed live for every response.</div>';
          Toast.success("Chat history cleared.");
        } catch (err) {
          Toast.error(err.message || "Could not clear chat.");
        }
      });
    }

    if (exportBtn) {
      exportBtn.addEventListener("click", async () => {
        try {
          const res = await Api.exportChat(getSessionId());
          const blob = new Blob([JSON.stringify(res.data, null, 2)], { type: "application/json" });
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = `chat-export-${Date.now()}.json`;
          a.click();
          URL.revokeObjectURL(url);
          Toast.success("Chat exported.");
        } catch (err) {
          Toast.error(err.message || "Could not export chat.");
        }
      });
    }
  }

  return { init, getSessionId, sendMessage };
})();

document.addEventListener("DOMContentLoaded", ChatModule.init);
