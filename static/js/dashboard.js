/**
 * dashboard.js
 * ------------
 * Renders statistics cards, the document library (both the "recent" list
 * on the dashboard view and the full list on the documents view), the
 * document-filter dropdown in chat, and the usage/cost view. Listens for
 * "documents:changed" and "usage:changed" events fired by other modules.
 */

const DashboardModule = (() => {
  let activeErpDomain = "";
  let cachedDocs = [];
  let searchQuery = "";

  function extIcon(ext) {
    return (ext || "").toUpperCase().slice(0, 4) || "DOC";
  }

  function erpBadge(doc) {
    const domain = (doc.erp_domain || "general").toLowerCase();
    const iconMap = {
      finance: "💼",
      hr: "👥",
      supply_chain: "📦",
      operations: "⚙️",
      sales: "🤝",
      legal: "⚖️",
      general: "🏛️",
    };
    const labelMap = {
      finance: "Finance",
      hr: "HR & Talent",
      supply_chain: "Supply Chain",
      operations: "Operations",
      sales: "Sales & CRM",
      legal: "Legal & Risk",
      general: "General",
    };
    const icon = iconMap[domain] || "📄";
    const label = labelMap[domain] || domain.toUpperCase();
    const badgeClass = `pill-erp-${domain.replace("_", "-")}`;

    let extra = "";
    if (doc.doc_type) extra += ` · ${doc.doc_type}`;
    if (doc.fiscal_period) extra += ` · ${doc.fiscal_period}`;

    return `<span class="pill-erp ${badgeClass}" title="${label}${extra}">${icon} ${label}${extra ? `<span style="font-weight:500; opacity:0.85;">${extra}</span>` : ""}</span>`;
  }

  function statusPill(doc) {
    const map = {
      processed: '<span class="pill pill-success">Processed</span>',
      processing: '<span class="pill pill-warning">Processing</span>',
      failed: '<span class="pill pill-danger">Failed</span>',
      pending: '<span class="pill pill-muted">Pending</span>',
    };
    return map[doc.status] || map.pending;
  }

  function renderDocRow(doc, { withDelete } = { withDelete: true }) {
    const row = document.createElement("div");
    row.className = "doc-row";
    row.innerHTML = `
      <div class="doc-icon">${extIcon(doc.extension)}</div>
      <div class="doc-meta">
        <div class="doc-name" style="display:flex; flex-wrap:wrap; align-items:center; gap:8px;">
          <span style="font-weight:600;">${doc.original_name}</span>
          ${erpBadge(doc)}
          <span style="font-size:10px; font-weight:600; padding:2px 6px; border-radius:4px; background:var(--color-surface-alt); border:1px solid var(--color-border); color:var(--color-text-muted);">🔒 ${doc.company_name ? doc.company_name + ' · ' : ''}${doc.owner_username || 'Private'}</span>
        </div>
        <div class="doc-sub">${doc.size_formatted || '0 KB'} · ${doc.total_pages} pages · ${doc.total_chunks} chunks</div>
      </div>
      ${statusPill(doc)}
      ${withDelete ? `<div class="doc-actions"><button class="icon-btn danger" data-doc-id="${doc.doc_id}" title="Delete">🗑️</button></div>` : ""}
    `;
    if (withDelete) {
      row.querySelector(".icon-btn.danger").addEventListener("click", async (e) => {
        const docId = e.currentTarget.getAttribute("data-doc-id");
        if (!confirm(`Delete "${doc.original_name}"? This removes its embeddings too.`)) return;
        try {
          await Api.deleteDocument(docId);
          Toast.success("Document deleted.");
          document.dispatchEvent(new CustomEvent("documents:changed"));
        } catch (err) {
          Toast.error(err.message || "Could not delete document.");
        }
      });
    }
    return row;
  }

  function renderDocList() {
    const recentList = document.getElementById("recentDocList");
    const filterSelect = document.getElementById("documentFilter");
    const q = searchQuery.trim().toLowerCase();
    const filtered = q
      ? cachedDocs.filter((d) =>
          (d.original_name || "").toLowerCase().includes(q) ||
          (d.erp_domain || "").toLowerCase().includes(q) ||
          (d.doc_type || "").toLowerCase().includes(q) ||
          (d.fiscal_period || "").toLowerCase().includes(q)
        )
      : cachedDocs;

    if (recentList) {
      recentList.innerHTML = "";
      if (!filtered.length) {
        recentList.innerHTML = `<div class="empty-state">No ${activeErpDomain ? activeErpDomain.replace('_', ' ') + ' ' : ''}documents match${q ? ` "${q}"` : ''}.</div>`;
      } else {
        filtered.forEach((doc) => recentList.appendChild(renderDocRow(doc, { withDelete: true })));
      }
    }

    if (filterSelect) {
      const currentValue = filterSelect.value;
      filterSelect.innerHTML = '<option value="">All documents in scope</option>';
      cachedDocs
        .filter((d) => d.status === "processed")
        .forEach((d) => {
          const opt = document.createElement("option");
          opt.value = d.original_name;
          opt.textContent = `[${(d.erp_domain || 'GEN').toUpperCase()}] ${d.original_name}`;
          filterSelect.appendChild(opt);
        });
      filterSelect.value = currentValue;
    }
  }

  async function refreshDocuments(domain = activeErpDomain) {
    try {
      const res = await Api.listDocuments(domain);
      cachedDocs = res.data || [];

      const activeFilterLabel = document.getElementById("dashActiveFilterLabel");
      if (activeFilterLabel) {
        const domainNames = {
          "": "All Domains",
          finance: "Finance & Accounting",
          hr: "HR & Talent",
          supply_chain: "Supply Chain",
          operations: "Operations & Mfg",
          sales: "Sales & CRM",
          legal: "Legal & Risk",
          general: "Corporate & General",
        };
        activeFilterLabel.textContent = domainNames[domain] || domain || "All Domains";
      }

      renderDocList();
    } catch (err) {
      Toast.error(err.message || "Could not load documents.");
    }
  }

  async function refreshStats() {
    try {
      const res = await Api.getStats();
      const s = res.data;
      const set = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
      };
      set("statDocuments", s.total_documents ?? 0);
      set("statPages", s.total_pages ?? 0);
      set("statChunks", s.total_chunks ?? 0);
      set("statProcessing", s.processing ?? 0);
      set("statFaithfulness", `${Math.round(s.avg_faithfulness ?? 100)}%`);

      // Update ERP domain distribution counts
      set("erpCount-all", s.total_documents ?? 0);
      if (s.erp_domain_breakdown) {
        for (const [dom, count] of Object.entries(s.erp_domain_breakdown)) {
          set(`erpCount-${dom}`, count);
        }
      }
    } catch (err) {
      // Non-fatal; stats card just stays at previous values.
    }
  }

  async function refreshUsage() {
    try {
      const res = await Api.getUsage();
      const u = res.data;
      const set = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
      };
      set("usageRequests", u.total_requests ?? 0);
      set("usageInputTokens", u.total_input_tokens ?? 0);
      set("usageOutputTokens", u.total_output_tokens ?? 0);
      set("usageCost", `$${(u.estimated_cost_usd ?? 0).toFixed(4)}`);
    } catch (err) {
      // Non-fatal.
    }
  }

  async function refreshHealth() {
    const pill = document.getElementById("healthPill");
    if (!pill) return;
    try {
      const res = await Api.getHealth();
      if (res.data.warnings && res.data.warnings.length) {
        pill.textContent = "⚠️ Needs API key";
        pill.className = "pill pill-warning";
      } else {
        pill.textContent = `● Online · ${res.data.provider || 'Live LLM'}`;
        pill.className = "pill pill-success";
      }
    } catch (err) {
      pill.textContent = "● Offline";
      pill.className = "pill pill-danger";
    }
  }

  async function refreshQuota() {
    try {
      const res = await Api.getUserQuota();
      const q = res.data;
      if (!q) return;
      const quotaText = document.getElementById("quotaText");
      const quotaBar = document.getElementById("quotaBar");
      const maxUploadText = document.getElementById("maxUploadSizeBadge");
      const dropzoneSub = document.getElementById("dropzoneSubSize");
      const dropzoneSubDash = document.getElementById("dropzoneSubDash");

      if (quotaText) {
        quotaText.textContent = `${q.used_formatted} / ${q.quota_mb} MB (${q.quota_pct}%)`;
      }
      if (quotaBar) {
        quotaBar.style.width = `${Math.min(100, q.quota_pct)}%`;
        if (q.quota_pct > 90) {
          quotaBar.style.background = "var(--color-danger)";
        } else if (q.quota_pct > 70) {
          quotaBar.style.background = "var(--color-warning)";
        } else {
          quotaBar.style.background = "var(--color-primary)";
        }
      }
      if (maxUploadText) {
        maxUploadText.textContent = `${q.max_file_size_formatted}`;
      }
      const desc = `Supports PDF, DOCX, XLSX, CSV, TXT, MD · up to ${q.max_file_size_formatted} per file · Storage: ${q.used_formatted} / ${q.quota_mb} MB`;
      if (dropzoneSub) dropzoneSub.textContent = desc;
      if (dropzoneSubDash) dropzoneSubDash.textContent = desc;
    } catch (err) {
      // Non-fatal
    }
  }

  function refreshAll() {
    refreshDocuments();
    refreshStats();
    refreshUsage();
    refreshHealth();
    refreshQuota();
  }

  function bindRefreshEmbeddings() {
    const btn = document.getElementById("refreshEmbeddingsBtn");
    if (!btn) return;
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      const original = btn.textContent;
      btn.innerHTML = '<span class="spinner dark"></span> Rebuilding...';
      try {
        const res = await Api.refreshEmbeddings();
        const { rebuilt, failed } = res.data;
        Toast.success(`Rebuilt embeddings for ${rebuilt.length} document(s).`);
        if (failed.length) Toast.warning(`${failed.length} document(s) failed to rebuild.`);
        refreshAll();
      } catch (err) {
        Toast.error(err.message || "Refresh failed.");
      } finally {
        btn.disabled = false;
        btn.textContent = original;
      }
    });
  }

  function bindErpDomainFilters() {
    function setActiveDomain(domain) {
      activeErpDomain = domain || "";

      // Sync dashboard cards
      document.querySelectorAll("#erpDomainGrid .erp-domain-card").forEach((card) => {
        if ((card.getAttribute("data-domain") || "") === activeErpDomain) {
          card.classList.add("active");
        } else {
          card.classList.remove("active");
        }
      });

      // Sync document library filter buttons
      document.querySelectorAll("#docErpFilterBar .erp-filter-btn").forEach((btn) => {
        if ((btn.getAttribute("data-domain") || "") === activeErpDomain) {
          btn.classList.add("active");
        } else {
          btn.classList.remove("active");
        }
      });

      // Optionally sync chat domain selector
      const chatSelect = document.getElementById("chatErpDomain");
      if (chatSelect && activeErpDomain) {
        chatSelect.value = activeErpDomain;
      }

      refreshDocuments(activeErpDomain);
    }

    // Bind dashboard cards
    document.querySelectorAll("#erpDomainGrid .erp-domain-card").forEach((card) => {
      card.addEventListener("click", () => {
        const dom = card.getAttribute("data-domain") || "";
        setActiveDomain(dom);
      });
    });

    // Bind document library filter buttons
    document.querySelectorAll("#docErpFilterBar .erp-filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const dom = btn.getAttribute("data-domain") || "";
        setActiveDomain(dom);
      });
    });
  }

  function init() {
    refreshAll();
    bindRefreshEmbeddings();
    bindErpDomainFilters();
    const searchInput = document.getElementById("docSearchInput");
    if (searchInput) {
      searchInput.addEventListener("input", (e) => {
        searchQuery = e.target.value || "";
        renderDocList();
      });
    }
    document.addEventListener("documents:changed", refreshAll);
    document.addEventListener("usage:changed", refreshUsage);
    setInterval(refreshHealth, 30000);
  }

  return { init, refreshAll };
})();

document.addEventListener("DOMContentLoaded", DashboardModule.init);
