/**
 * api.js
 * ------
 * Thin wrapper around fetch() for every backend endpoint.
 * Provides unified API calls for RAG queries, real-time evaluation,
 * reliability engineering metrics, and benchmark testing.
 */

const Api = (() => {
  async function request(url, options = {}) {
    const res = await fetch(url, options);
    let body;
    try {
      body = await res.json();
    } catch (e) {
      body = { success: false, message: "Invalid server response." };
    }
    if (!res.ok || body.success === false) {
      const err = new Error(body.message || `Request failed (${res.status})`);
      err.data = body;
      throw err;
    }
    return body;
  }

  return {
    uploadFiles(fileList, erpDomain = null) {
      const formData = new FormData();
      for (const file of fileList) formData.append("files", file);
      if (erpDomain) formData.append("erp_domain", erpDomain);
      return request("/api/upload", { method: "POST", body: formData });
    },

    listDocuments(erpDomain = null) {
      const url = erpDomain ? `/api/documents?erp_domain=${encodeURIComponent(erpDomain)}` : "/api/documents";
      return request(url);
    },

    getErpDomains() {
      return request("/api/erp/domains");
    },

    getUserQuota() {
      return request("/api/documents/quota");
    },

    updateFileSettings(maxFileSizeMb) {
      return request("/api/documents/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ max_file_size_mb: parseInt(maxFileSizeMb, 10) }),
      });
    },

    deleteDocument(docId) {
      return request(`/api/documents/${docId}`, { method: "DELETE" });
    },

    refreshEmbeddings() {
      return request("/api/documents/refresh-embeddings", { method: "POST" });
    },

    askQuestion(question, sessionId, documentFilter, erpDomain = null, agentMode = false) {
      return request("/api/chat/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          session_id: sessionId,
          document_filter: documentFilter || null,
          erp_domain: erpDomain || null,
          agent_mode: Boolean(agentMode),
        }),
      });
    },

    clearChat(sessionId) {
      return request("/api/chat/clear", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId }),
      });
    },

    exportChat(sessionId) {
      return request(`/api/chat/export?session_id=${encodeURIComponent(sessionId)}`);
    },

    getStats() {
      return request("/api/stats");
    },

    getUsage() {
      return request("/api/usage");
    },

    getHealth() {
      return request("/api/health");
    },

    // --- RAG Evaluation & Benchmarking ---
    getEvalStats() {
      return request("/api/eval/stats");
    },

    getRecentEvaluations(limit = 20) {
      return request(`/api/eval/recent?limit=${limit}`);
    },

    getRetrievalConfigs() {
      return request("/api/eval/configs");
    },

    setRetrievalConfig(preset) {
      return request("/api/eval/configs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset }),
      });
    },

    runBenchmark(scenario, retrievalSetting, requestCount) {
      return request("/api/eval/benchmark/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario,
          retrieval_setting: retrievalSetting,
          request_count: requestCount,
          async: true,
        }),
      });
    },

    getBenchmarkStatus() {
      return request("/api/eval/benchmark/status");
    },

    // --- Reliability Engineering ---
    getReliabilityStats() {
      return request("/api/reliability/stats");
    },

    resetCircuitBreaker() {
      return request("/api/reliability/circuit-breaker/reset", { method: "POST" });
    },

    updateReliabilityConfig(config) {
      return request("/api/reliability/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(config),
      });
    },

    updateStandinConfig(config) {
      return request("/api/reliability/standin/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(config),
      });
    },

    // --- Agentic GenAI, Guardrails & Agent Evals ---
    getAgentTools() {
      return request("/api/agent/tools");
    },

    runAgent(question, sessionId, erpDomain = null, useCache = true) {
      return request("/api/agent/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          session_id: sessionId,
          erp_domain: erpDomain || null,
          use_cache: useCache,
        }),
      });
    },

    clearAgentCache() {
      return request("/api/agent/cache/clear", { method: "POST" });
    },

    getGuardrailsStatus() {
      return request("/api/guardrails/status");
    },

    updateGuardrailsConfig(config) {
      return request("/api/guardrails/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(config),
      });
    },

    checkGuardrailsSandbox(textOrPayload, stage = "input") {
      const payload =
        textOrPayload && typeof textOrPayload === "object"
          ? { text: textOrPayload.text || "", stage: textOrPayload.stage || stage }
          : { text: textOrPayload || "", stage };
      return request("/api/guardrails/check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    },

    checkGuardrail(textOrPayload, stage = "input") {
      return this.checkGuardrailsSandbox(textOrPayload, stage);
    },

    checkGuardrails(textOrPayload, stage = "input") {
      return this.checkGuardrailsSandbox(textOrPayload, stage);
    },

    checkGuadrial(textOrPayload, stage = "input") {
      return this.checkGuardrailsSandbox(textOrPayload, stage);
    },

    getAgentEvalsSummary() {
      return request("/api/agent/evals/summary");
    },

    runAgentEvalsSuite(suite = "full") {
      return request("/api/agent/evals/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ suite }),
      });
    },
  };
})();
