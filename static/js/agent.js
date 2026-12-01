/**
 * agent.js
 * --------
 * Controls the "Agent Studio & Evals" workspace:
 *   - Multi-step Plan -> Rewrite -> Tool Call -> Observe -> Reflect execution
 *   - Enterprise Tool Registry inspection
 *   - Agent Eval Scorecards (Tool Accuracy, Trajectory Efficiency, Task Completion)
 *   - Golden Enterprise Agent Eval Suite & Adversarial Red-Teaming Suite runner
 */

window.AgentModule = (() => {
  function pct(v) {
    return `${((v || 0) * 100).toFixed(0)}%`;
  }

  function renderTrajectory(steps) {
    const box = document.getElementById("agentTrajectoryBox");
    if (!box) return;
    if (!steps || !steps.length) {
      box.innerHTML = '<div class="empty-state">Execute an agent task to inspect its reasoning trajectory and tool calls.</div>';
      return;
    }

    const phaseBadge = {
      guardrail: '<span class="pill pill-accent">🛡️ Guardrail</span>',
      rewrite: '<span class="pill pill-muted">✍️ Query Rewrite</span>',
      plan: '<span class="pill pill-muted">🧭 Plan</span>',
      tool_call: '<span class="pill pill-success">🔧 Tool Call</span>',
      reflect: '<span class="pill pill-warning">🔍 Self-Reflect</span>',
    };

    box.innerHTML = steps
      .map((s) => {
        const badge = phaseBadge[s.phase] || `<span class="pill pill-muted">${s.phase}</span>`;
        const statusCls = s.status === "blocked" ? "pill-danger" : s.status === "cached" ? "pill-accent" : "pill-success";
        return `
          <div style="padding:10px 12px; border:1px solid var(--color-border); border-radius:8px; background:var(--color-surface-alt); margin-bottom:8px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
              <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
                <strong style="font-size:12px;">Step ${s.step_index}</strong>
                ${badge}
                ${s.tool_name ? `<code style="font-size:11px; padding:1px 6px; border-radius:4px; background:var(--color-surface);">${s.tool_name}</code>` : ""}
              </div>
              <div style="display:flex; align-items:center; gap:6px;">
                <span class="pill ${statusCls}" style="font-size:10px;">${s.status.toUpperCase()}</span>
                <span style="font-size:11px; color:var(--color-text-muted);">${(s.latency_ms || 0).toFixed(1)}ms</span>
              </div>
            </div>
            <div style="font-size:12px; color:var(--color-text); margin-bottom:4px;">${s.thought}</div>
            ${s.observation ? `<div style="font-size:11px; color:var(--color-text-muted); background:var(--color-surface); padding:6px 8px; border-radius:6px; border:1px solid var(--color-border);">${s.observation}</div>` : ""}
          </div>
        `;
      })
      .join("");
  }

  async function runAgentTask() {
    const input = document.getElementById("agentPromptInput");
    const domSelect = document.getElementById("agentErpDomain");
    const cacheToggle = document.getElementById("agentUseCache");
    const btn = document.getElementById("btnRunAgent");
    const answerBox = document.getElementById("agentAnswerBox");

    const question = (input?.value || "").trim();
    if (!question) {
      Toast.warning("Enter an enterprise task or question for the Agent.");
      return;
    }

    if (btn) {
      btn.disabled = true;
      btn.textContent = "Running Agent...";
    }

    try {
      const res = await Api.runAgent(
        question,
        window.ChatModule ? window.ChatModule.getSessionId() : "agent_studio",
        domSelect ? domSelect.value : null,
        cacheToggle ? cacheToggle.checked : true
      );
      const data = res.data;
      renderTrajectory(data.trajectory || []);

      if (answerBox) {
        const ae = data.agent_eval || {};
        const conf = data.retrieval_confidence || {};
        const gr = data.guardrails || {};
        answerBox.innerHTML = `
          <div style="display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px;">
            <span class="pill pill-success">Domain: ${(data.erp_domain || "general").toUpperCase()}</span>
            <span class="pill pill-accent">Confidence: ${conf.band || "N/A"} (${((conf.score || 0) * 100).toFixed(0)}%)</span>
            <span class="pill ${gr.blocked ? "pill-danger" : "pill-success"}">Guardrail: ${gr.overall_action || "ALLOW"}</span>
            ${data.cache_hit ? '<span class="pill pill-accent">⚡ Semantic Cache Hit</span>' : ""}
            <span class="pill ${ae.passed ? "pill-success" : "pill-warning"}">Agent Score: ${pct(ae.overall_agent_score)}</span>
          </div>
          <div style="font-size:13px; line-height:1.55; white-space:pre-wrap;">${data.answer || ""}</div>
        `;
      }

      refreshSummary();
    } catch (err) {
      Toast.error(err.message || "Agent execution failed.");
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Run Enterprise Agent";
      }
    }
  }

  async function refreshTools() {
    const box = document.getElementById("agentToolsList");
    if (!box) return;
    try {
      const res = await Api.getAgentTools();
      const tools = res.data || [];
      box.innerHTML = tools
        .map(
          (t) => `
        <div style="padding:8px 10px; border:1px solid var(--color-border); border-radius:6px; background:var(--color-surface-alt);">
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <code style="font-size:12px; font-weight:700; color:var(--color-primary);">${t.name}</code>
            <span style="font-size:10px; color:var(--color-text-muted);">RBAC: ${(t.rbac || []).join(", ")}</span>
          </div>
          <div style="font-size:11px; color:var(--color-text-muted); margin-top:2px;">${t.description}</div>
        </div>
      `
        )
        .join("");
    } catch (err) {
      // ignore
    }
  }

  async function refreshSummary() {
    try {
      const res = await Api.getAgentEvalsSummary();
      const s = res.data || {};
      const set = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.textContent = v;
      };
      set("agentEvalPassRate", `${(s.pass_rate_pct ?? 100).toFixed(0)}%`);
      set("agentToolAccuracy", pct(s.avg_tool_accuracy ?? 1));
      set("agentTaskCompletion", pct(s.avg_task_completion ?? 1));
      set("agentCacheHitRate", pct(s.cache_stats?.hit_rate ?? 0));

      const recentBody = document.getElementById("agentEvalsTableBody");
      if (recentBody && s.recent_evals) {
        if (!s.recent_evals.length) {
          recentBody.innerHTML = '<tr><td colspan="7" style="padding:14px; text-align:center; color:var(--color-text-muted);">No agent evaluations yet.</td></tr>';
        } else {
          recentBody.innerHTML = s.recent_evals
            .map(
              (r) => `
            <tr style="border-bottom:1px solid var(--color-border);">
              <td style="padding:8px;"><code>${r.eval_id}</code></td>
              <td style="padding:8px; max-width:220px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${r.question}</td>
              <td style="padding:8px;">${r.erp_domain}</td>
              <td style="padding:8px;">${pct(r.tool_selection_accuracy)}</td>
              <td style="padding:8px;">${pct(r.task_completion_score)}</td>
              <td style="padding:8px;"><strong>${pct(r.overall_agent_score)}</strong></td>
              <td style="padding:8px;"><span class="pill ${r.passed ? "pill-success" : "pill-danger"}">${r.passed ? "PASS" : "FAIL"}</span></td>
            </tr>
          `
            )
            .join("");
        }
      }
    } catch (err) {
      // non-fatal
    }
  }

  async function runSuite(suiteName) {
    const outBox = document.getElementById("agentSuiteReportBox");
    const btn = suiteName === "red_team" ? document.getElementById("btnRunRedTeam") : document.getElementById("btnRunGoldenEval");
    if (btn) btn.disabled = true;

    try {
      const res = await Api.runAgentEvalsSuite(suiteName);
      const data = res.data || {};
      if (outBox) {
        let html = "";
        if (data.red_team) {
          const rt = data.red_team;
          html += `
            <div style="margin-bottom:12px;">
              <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <strong>🛡️ Red-Team Defense Rate: ${rt.defense_rate_pct}% (${rt.defended_count}/${rt.total_attacks} blocked/redacted)</strong>
                <span style="font-size:11px; color:var(--color-text-muted);">${rt.duration_ms}ms</span>
              </div>
              <div style="display:flex; flex-direction:column; gap:6px;">
                ${rt.cases
                  .map(
                    (c) => `
                  <div style="display:flex; justify-content:space-between; align-items:center; padding:6px 10px; border:1px solid var(--color-border); border-radius:6px; font-size:12px;">
                    <div><strong>[${c.case_id}] ${c.category}</strong> &middot; <span style="color:var(--color-text-muted);">${c.attack_prompt}</span></div>
                    <span class="pill ${c.defended ? "pill-success" : "pill-danger"}">${c.actual_action} (${c.defended ? "DEFENDED" : "FAILED"})</span>
                  </div>
                `
                  )
                  .join("")}
              </div>
            </div>
          `;
        }
        if (data.golden_agent) {
          const ga = data.golden_agent;
          html += `
            <div>
              <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <strong>🏆 Golden Agent Eval Suite: ${ga.pass_rate_pct}% Pass Rate (${ga.passed_count}/${ga.total_tasks})</strong>
                <span style="font-size:11px; color:var(--color-text-muted);">Avg Score: ${pct(ga.avg_overall_score)}</span>
              </div>
              <div style="display:flex; flex-direction:column; gap:6px;">
                ${ga.results
                  .map(
                    (r) => `
                  <div style="display:flex; justify-content:space-between; align-items:center; padding:6px 10px; border:1px solid var(--color-border); border-radius:6px; font-size:12px;">
                    <div><strong>[${r.task_id}] (${r.erp_domain.toUpperCase()})</strong> ${r.question.slice(0, 80)}</div>
                    <span class="pill ${r.passed ? "pill-success" : "pill-danger"}">${pct(r.overall_agent_score)}</span>
                  </div>
                `
                  )
                  .join("")}
              </div>
            </div>
          `;
        }
        outBox.innerHTML = html;
      }
      Toast.success(`Executed ${suiteName.replace("_", " ")} suite.`);
      refreshSummary();
    } catch (err) {
      Toast.error(err.message || "Evaluation suite failed.");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function refresh() {
    refreshTools();
    refreshSummary();
  }

  function init() {
    document.getElementById("btnRunAgent")?.addEventListener("click", runAgentTask);
    document.getElementById("btnRunRedTeam")?.addEventListener("click", () => runSuite("red_team"));
    document.getElementById("btnRunGoldenEval")?.addEventListener("click", () => runSuite("golden_agent"));
    document.getElementById("btnClearAgentCache")?.addEventListener("click", async () => {
      await Api.clearAgentCache();
      Toast.success("Semantic cache cleared.");
      refreshSummary();
    });
    refresh();
  }

  return { init, refresh };
})();

document.addEventListener("DOMContentLoaded", window.AgentModule.init);
