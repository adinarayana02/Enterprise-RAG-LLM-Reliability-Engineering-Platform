/**
 * eval.js
 * -------
 * Powers the RAG Evaluation view:
 *   - Real-time production quality scorecard updates (Faithfulness, Relevance, Citation Accuracy, Grounded Ratio)
 *   - Interactive Retrieval Configuration matrix preset switcher (Baseline, Balanced, Advanced)
 *   - Live production answer grade distribution bars
 *   - Real-time evaluated query audit log table with claim inspections
 */

const EvalModule = (() => {
  async function refreshEvalStats() {
    try {
      const res = await Api.getEvalStats();
      const { metrics, active_retrieval_config } = res.data;

      // Update scorecard values
      const set = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
      };

      set("evalFaithfulness", `${metrics.avg_faithfulness}%`);
      set("evalRelevance", `${metrics.avg_context_relevance}%`);
      set("evalCitations", `${metrics.avg_citation_accuracy}%`);
      set("evalGroundedRatio", `${metrics.grounded_ratio_pct}%`);

      // Update grade distribution
      const grades = metrics.grade_distribution || {};
      const total = metrics.total_evaluated || 0;

      const updateGradeBar = (countId, barId, count) => {
        const pct = total > 0 ? ((count / total) * 100).toFixed(0) : 0;
        set(countId, `${count} (${pct}%)`);
        const bar = document.getElementById(barId);
        if (bar) bar.style.width = `${pct}%`;
      };

      updateGradeBar("gradeCountCited", "gradeBarCited", grades.CORRECT_AND_CITED || 0);
      updateGradeBar("gradeCountRefusal", "gradeBarRefusal", grades.CORRECT_REFUSAL || 0);
      updateGradeBar("gradeCountBadRefusal", "gradeBarBadRefusal", grades.INCORRECT_REFUSAL || 0);
      updateGradeBar("gradeCountIncorrect", "gradeBarIncorrect", grades.INCORRECT || 0);

      // Update active preset UI
      updateActivePresetUI(active_retrieval_config ? active_retrieval_config.name.toLowerCase() : "balanced");

      // Update chat view preset label & selector
      const presetKey = active_retrieval_config ? active_retrieval_config.name.toLowerCase() : "balanced";
      const chatPresetLabel = document.getElementById("chatActivePreset");
      if (chatPresetLabel && active_retrieval_config) {
        chatPresetLabel.textContent = `${active_retrieval_config.name} (${active_retrieval_config.description})`;
      }
      const chatPresetSelect = document.getElementById("chatPresetSelect");
      if (chatPresetSelect && chatPresetSelect.value !== presetKey) {
        chatPresetSelect.value = presetKey;
      }

    } catch (err) {
      console.warn("Could not load evaluation statistics:", err);
    }
  }

  function updateActivePresetUI(activeKey) {
    ["baseline", "balanced", "advanced"].forEach(k => {
      const card = document.getElementById(`presetCard-${k}`);
      const badge = document.getElementById(`presetBadge-${k}`);
      if (card && badge) {
        const isActive = (k === activeKey);
        card.style.borderColor = isActive ? "var(--color-primary)" : "var(--color-border)";
        badge.className = isActive ? "pill pill-success" : "pill pill-muted";
        badge.textContent = isActive ? "Active" : "Inactive";
      }
    });
  }

  async function refreshRecentEvaluations() {
    try {
      const res = await Api.getRecentEvaluations(15);
      const rows = res.data || [];
      const tbody = document.getElementById("evalLogTableBody");
      if (!tbody) return;

      if (!rows.length) {
        tbody.innerHTML = '<tr><td colspan="8" style="padding:16px; text-align:center; color:var(--color-text-muted);">No evaluation records yet. Ask questions in Chat or run a Benchmark.</td></tr>';
        return;
      }

      tbody.innerHTML = "";
      rows.forEach(r => {
        const tr = document.createElement("tr");
        tr.style.borderBottom = "1px solid var(--color-border)";

        let gradeBadge = '<span class="pill pill-muted">Unknown</span>';
        if (r.answer_grade === "CORRECT_AND_CITED") {
          gradeBadge = '<span class="pill pill-success" style="font-weight:600;">CORRECT_AND_CITED</span>';
        } else if (r.answer_grade === "CORRECT_REFUSAL") {
          gradeBadge = '<span class="pill pill-accent" style="font-weight:600;">CORRECT_REFUSAL</span>';
        } else if (r.answer_grade === "INCORRECT_REFUSAL") {
          gradeBadge = '<span class="pill pill-warning" style="font-weight:600;">INCORRECT_REFUSAL</span>';
        } else {
          gradeBadge = '<span class="pill pill-danger" style="font-weight:600;">INCORRECT</span>';
        }

        const faithPct = (r.faithfulness_score * 100).toFixed(0);
        const relPct = (r.context_relevance_score * 100).toFixed(0);
        const citeStr = `${r.citations_verified_count} / ${r.citations_total_count}`;
        const latMs = r.total_ms ? `${r.total_ms.toFixed(0)}ms` : "0ms";
        const shortQ = r.question ? (r.question.length > 35 ? r.question.slice(0, 35) + "..." : r.question) : "N/A";

        tr.innerHTML = `
          <td style="padding:8px; font-family:monospace; font-size:11px;">${r.request_id}</td>
          <td style="padding:8px;" title="${r.question}">${shortQ}</td>
          <td style="padding:8px;">${gradeBadge}</td>
          <td style="padding:8px; font-weight:600;">${faithPct}%</td>
          <td style="padding:8px; font-weight:600;">${relPct}%</td>
          <td style="padding:8px;">${citeStr}</td>
          <td style="padding:8px; color:var(--color-text-muted);">${latMs}</td>
          <td style="padding:8px;">
            <button class="btn btn-secondary btn-inspect-row" style="font-size:10px; padding:2px 6px;">Inspect</button>
          </td>
        `;

        tr.querySelector(".btn-inspect-row").addEventListener("click", () => {
          alert(
            `Evaluation Report (${r.request_id}):\n\n` +
            `Question: ${r.question}\n` +
            `Answer Grade: ${r.answer_grade}\n` +
            `Faithfulness: ${faithPct}%\n` +
            `Context Relevance: ${relPct}%\n` +
            `Citation Accuracy: ${(r.citation_accuracy * 100).toFixed(0)}%\n` +
            `Provider: ${r.provider}\n` +
            `Preset: ${r.retrieval_setting}\n` +
            `Latency: ${latMs} (First Token: ${r.first_token_ms}ms)\n\n` +
            `Answer Snippet:\n${r.answer.slice(0, 250)}...`
          );
        });

        tbody.appendChild(tr);
      });
    } catch (err) {
      console.warn("Could not load recent evaluations:", err);
    }
  }

  function initPresetSwitchers() {
    ["baseline", "balanced", "advanced"].forEach(k => {
      const card = document.getElementById(`presetCard-${k}`);
      if (card) {
        card.addEventListener("click", async () => {
          try {
            const res = await Api.setRetrievalConfig(k);
            Toast.success(`Active retrieval preset set to ${res.data.name}`);
            refreshEvalStats();
          } catch (err) {
            Toast.error(err.message || "Could not switch preset.");
          }
        });
      }
    });
    const chatPresetSelect = document.getElementById("chatPresetSelect");
    if (chatPresetSelect) {
      chatPresetSelect.addEventListener("change", async (e) => {
        try {
          const res = await Api.setRetrievalConfig(e.target.value);
          Toast.success(`Retrieval preset switched to ${res.data.name}`);
          refreshEvalStats();
        } catch (err) {
          Toast.error(err.message || "Could not switch preset.");
        }
      });
    }
  }

  function init() {
    initPresetSwitchers();
    refreshEvalStats();
    refreshRecentEvaluations();

    document.addEventListener("eval:changed", () => {
      refreshEvalStats();
      refreshRecentEvaluations();
    });
  }

  return { init, refreshEvalStats, refreshRecentEvaluations };
})();

document.addEventListener("DOMContentLoaded", EvalModule.init);
