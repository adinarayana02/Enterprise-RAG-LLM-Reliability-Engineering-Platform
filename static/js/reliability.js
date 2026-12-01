/**
 * reliability.js
 * --------------
 * Powers the Reliability & Benchmarks view:
 *   - Operational health telemetry (Circuit Breaker state, Concurrency, Queue, RPM, Latency percentiles)
 *   - Manual Circuit Breaker reset
 *   - Stand-in Provider simulator tunables (simulated rate limits, latency, error rates)
 *   - Automated scenario benchmark execution & live progress tracker
 */

const ReliabilityModule = (() => {
  let benchmarkPollInterval = null;

  async function refreshReliabilityStats() {
    try {
      const res = await Api.getReliabilityStats();
      const { telemetry, active_provider, standin_settings } = res.data;

      const set = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
      };

      // Circuit Breaker
      const circuitEl = document.getElementById("relCircuitState");
      if (circuitEl) {
        circuitEl.textContent = telemetry.circuit_state;
        if (telemetry.circuit_state === "CLOSED") {
          circuitEl.style.color = "var(--color-success)";
        } else if (telemetry.circuit_state === "HALF_OPEN") {
          circuitEl.style.color = "var(--color-warning)";
        } else {
          circuitEl.style.color = "var(--color-danger)";
        }
      }

      // Concurrency & Queue
      set("relConcurrency", `${telemetry.active_concurrency} / ${telemetry.max_concurrency}`);
      set("relQueue", `Queue: ${telemetry.current_queue_depth} (Peak: ${telemetry.peak_queue_depth})`);

      // Rate Limits
      set("relRPM", `${telemetry.rpm_current} / ${telemetry.rpm_limit}`);
      set("relTPM", `TPM: ${telemetry.tpm_current.toLocaleString()} / ${telemetry.tpm_limit.toLocaleString()}`);

      // Latencies
      set("relLatencyP50", `${telemetry.latency_p50_ms.toFixed(0)} / ${telemetry.latency_p95_ms.toFixed(0)} / ${telemetry.latency_p99_ms.toFixed(0)}`);

      // Update standin controls if present
      if (standin_settings) {
        const baseLatInput = document.getElementById("inputBaseLatency");
        const failRateInput = document.getElementById("inputFailureRate");
        const simRateCheck = document.getElementById("checkSimRateLimit");
        const baseLatLabel = document.getElementById("labelBaseLatency");
        const failRateLabel = document.getElementById("labelFailureRate");

        if (baseLatLabel) baseLatLabel.textContent = `${standin_settings.base_latency_ms}ms`;
        if (failRateLabel) failRateLabel.textContent = `${(standin_settings.failure_rate * 100).toFixed(0)}%`;
      }

    } catch (err) {
      console.warn("Could not load reliability telemetry:", err);
    }
  }

  function initCircuitBreakerReset() {
    const btn = document.getElementById("btnResetCircuit");
    if (btn) {
      btn.addEventListener("click", async () => {
        try {
          await Api.resetCircuitBreaker();
          Toast.success("Circuit breaker reset to CLOSED.");
          refreshReliabilityStats();
        } catch (err) {
          Toast.error(err.message || "Could not reset circuit breaker.");
        }
      });
    }
  }

  function initStandinControls() {
    const baseLatInput = document.getElementById("inputBaseLatency");
    const failRateInput = document.getElementById("inputFailureRate");
    const simRateCheck = document.getElementById("checkSimRateLimit");
    const selectProvider = document.getElementById("selectProvider");
    const btnSave = document.getElementById("btnSaveStandin");

    if (baseLatInput) {
      baseLatInput.addEventListener("input", (e) => {
        const lbl = document.getElementById("labelBaseLatency");
        if (lbl) lbl.textContent = `${e.target.value}ms`;
      });
    }

    if (failRateInput) {
      failRateInput.addEventListener("input", (e) => {
        const lbl = document.getElementById("labelFailureRate");
        if (lbl) lbl.textContent = `${(parseFloat(e.target.value) * 100).toFixed(0)}%`;
      });
    }

    if (btnSave) {
      btnSave.addEventListener("click", async () => {
        try {
          const baseLatency = parseFloat(baseLatInput ? baseLatInput.value : "320");
          const failureRate = parseFloat(failRateInput ? failRateInput.value : "0.0");
          const simRateLimit = simRateCheck ? simRateCheck.checked : false;
          const provider = selectProvider ? selectProvider.value : "standin";

          // Save standin config
          await Api.updateStandinConfig({
            base_latency_ms: baseLatency,
            failure_rate: failureRate,
            simulate_rate_limit: simRateLimit,
          });

          // Save provider selection
          await Api.updateReliabilityConfig({
            provider: provider,
          });

          Toast.success("Reliability and Provider settings applied.");
          refreshReliabilityStats();
        } catch (err) {
          Toast.error(err.message || "Could not save reliability settings.");
        }
      });
    }
  }

  function initBenchmarkRunner() {
    const btnRun = document.getElementById("btnRunBenchmark");
    const selectScenario = document.getElementById("selectScenario");
    const selectReqCount = document.getElementById("selectReqCount");

    if (btnRun) {
      btnRun.addEventListener("click", async () => {
        const scenario = selectScenario ? selectScenario.value : "Steady Load";
        const count = parseInt(selectReqCount ? selectReqCount.value : "10", 10);

        btnRun.disabled = true;
        const progressBox = document.getElementById("benchProgressBox");
        const progressBar = document.getElementById("benchProgressBar");
        const statusText = document.getElementById("benchStatusText");
        const progressText = document.getElementById("benchProgressText");

        if (progressBox) progressBox.style.display = "block";
        if (statusText) statusText.textContent = `Running ${scenario}...`;
        if (progressBar) progressBar.style.width = "0%";
        if (progressText) progressText.textContent = `0 / ${count}`;

        try {
          await Api.runBenchmark(scenario, "Balanced", count);
          Toast.info(`Benchmark '${scenario}' started.`);

          // Start polling status
          if (benchmarkPollInterval) clearInterval(benchmarkPollInterval);
          benchmarkPollInterval = setInterval(async () => {
            try {
              const res = await Api.getBenchmarkStatus();
              const status = res.data;

              if (progressBar && status.total > 0) {
                const pct = Math.min(100, Math.round((status.completed / status.total) * 100));
                progressBar.style.width = `${pct}%`;
                if (progressText) progressText.textContent = `${status.completed} / ${status.total}`;
              }

              if (status.status === "completed") {
                clearInterval(benchmarkPollInterval);
                btnRun.disabled = false;
                if (statusText) statusText.textContent = "Benchmark completed!";
                Toast.success(`Benchmark scenario '${scenario}' completed successfully!`);

                // Render result summary
                if (status.last_result) {
                  renderBenchmarkReport(status.last_result);
                }

                refreshReliabilityStats();
                document.dispatchEvent(new CustomEvent("eval:changed"));
              } else if (status.status === "error") {
                clearInterval(benchmarkPollInterval);
                btnRun.disabled = false;
                if (statusText) statusText.textContent = "Benchmark failed.";
                Toast.error(status.error || "Benchmark encountered an error.");
              }
            } catch (pollErr) {
              console.warn("Benchmark poll error:", pollErr);
            }
          }, 600);

        } catch (err) {
          btnRun.disabled = false;
          if (progressBox) progressBox.style.display = "none";
          Toast.error(err.message || "Failed to start benchmark.");
        }
      });
    }
  }

  function renderBenchmarkReport(report) {
    const card = document.getElementById("benchmarkReportCard");
    if (!card) return;
    card.style.display = "block";

    const set = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = val;
    };

    set("benchReportSuccess", `${report.success_rate_pct}% (${report.successful_requests}/${report.total_requests})`);
    set("benchReportLatency", `${report.latency_total_p50_ms} / ${report.latency_total_p95_ms} ms`);
    set("benchReportRPM", `${report.rpm_achieved} RPM`);
    set("benchReportCost", `$${report.estimated_cost_per_1000_answers_usd.toFixed(4)}`);
  }

  function init() {
    initCircuitBreakerReset();
    initStandinControls();
    initBenchmarkRunner();
    refreshReliabilityStats();
  }

  return { init, refreshReliabilityStats };
})();

document.addEventListener("DOMContentLoaded", ReliabilityModule.init);
