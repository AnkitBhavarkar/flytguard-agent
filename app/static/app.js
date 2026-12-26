"use strict";

const state = {
  processingScenarios: new Set(),
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function clearNode(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

function showBanner(message, type = "success") {
  const banner = document.getElementById("global-banner");
  banner.textContent = message;
  banner.className = `banner ${type}`;
}

function hideBanner() {
  const banner = document.getElementById("global-banner");
  banner.className = "banner hidden";
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  let data = {};
  try {
    data = await res.json();
  } catch {
    data = {};
  }
  if (!res.ok) {
    const detail = data.detail || `Request failed (${res.status})`;
    throw new Error(detail);
  }
  return data;
}

function severityClass(sev) {
  if (sev === "CRITICAL") return "pill pill-critical";
  if (sev === "HIGH") return "pill pill-high";
  if (sev === "MEDIUM") return "pill pill-warn";
  if (sev === "LOW") return "pill pill-info";
  return "pill pill-muted";
}

function provenanceClass(source) {
  if (source === "visual_ai") return "pill pill-ok";
  if (source === "simulated") return "pill pill-info";
  if (source === "mock_vision") return "pill pill-warn";
  if (source === "vision_failed") return "pill pill-critical";
  return "pill pill-muted";
}

async function loadHealth() {
  const pill = document.getElementById("health-pill");
  try {
    const data = await fetchJson("/api/health");
    pill.textContent = `API: ${data.status} · DB: ${data.database}`;
    pill.className = "pill pill-ok";
  } catch (err) {
    pill.textContent = "API Offline";
    pill.className = "pill pill-critical";
  }
}

async function loadSummary() {
  const data = await fetchJson("/api/dashboard/summary");
  const c = data.counts;
  document.getElementById("metric-frames").textContent = c.total_frames;
  document.getElementById("metric-entities").textContent = c.total_entities;
  document.getElementById("metric-open-alerts").textContent = c.open_alerts;
  document.getElementById("metric-critical-alerts").textContent = c.critical_alerts;
  document.getElementById("metric-scenarios").textContent = c.processed_scenarios;

  const telBody = document.getElementById("telemetry-body");
  clearNode(telBody);

  const tel = data.latest_telemetry;
  if (!tel) {
    telBody.appendChild(
      el("p", "empty-state", "No telemetry recorded yet. Process a scenario to view simulated telemetry.")
    );
    return;
  }

  const grid = el("div", "telemetry-grid");

  const batItem = el("div", "tel-item");
  batItem.appendChild(el("span", "tel-label", "Battery (Simulated)"));
  batItem.appendChild(el("strong", "", `${tel.battery_pct}%`));
  const bar = el("div", "battery-bar");
  const fill = el("div", tel.battery_pct < 20 ? "battery-fill low" : "battery-fill");
  fill.style.width = `${Math.max(0, Math.min(100, tel.battery_pct))}%`;
  bar.appendChild(fill);
  batItem.appendChild(bar);
  grid.appendChild(batItem);

  const altItem = el("div", "tel-item");
  altItem.appendChild(el("span", "tel-label", "Altitude"));
  altItem.appendChild(el("strong", "", `${tel.altitude_m} m`));
  grid.appendChild(altItem);

  const zoneItem = el("div", "tel-item");
  zoneItem.appendChild(el("span", "tel-label", "Current Zone"));
  zoneItem.appendChild(el("strong", "", tel.zone));
  grid.appendChild(zoneItem);

  const dockItem = el("div", "tel-item");
  dockItem.appendChild(el("span", "tel-label", "Dock State"));
  dockItem.appendChild(el("strong", "", tel.dock_state));
  grid.appendChild(dockItem);

  const tsItem = el("div", "tel-item");
  tsItem.appendChild(el("span", "tel-label", "Sim Timestamp"));
  tsItem.appendChild(el("strong", "", tel.sim_timestamp));
  grid.appendChild(tsItem);

  telBody.appendChild(grid);

  const safetyBox = el(
    "div",
    tel.undock_suppressed ? "safety-box suppressed" : "safety-box"
  );
  safetyBox.appendChild(
    el(
      "strong",
      "",
      tel.undock_suppressed
        ? "Undock Suppressed (Safety Policy): "
        : "Drone Advisory: "
    )
  );
  safetyBox.appendChild(document.createTextNode(tel.safety_recommendation));
  telBody.appendChild(safetyBox);
}

async function loadScenarioSummaries(scenarios) {
  const container = document.getElementById("scenario-summaries-list");
  clearNode(container);

  const select = document.getElementById("qa-scenario-select");
  const prevSelected = select.value;
  clearNode(select);
  const allOpt = document.createElement("option");
  allOpt.value = "";
  allOpt.textContent = "All Processed Scenarios";
  select.appendChild(allOpt);

  const processed = (scenarios || []).filter((s) => s.processed);
  if (!processed.length) {
    container.appendChild(
      el("p", "empty-state", "Process a scenario to generate its one-sentence security summary.")
    );
    return;
  }

  for (const scen of processed) {
    const opt = document.createElement("option");
    opt.value = scen.scenario_id;
    opt.textContent = scen.name;
    select.appendChild(opt);

    try {
      const s = await fetchJson(`/api/scenarios/${encodeURIComponent(scen.scenario_id)}/summary`);
      const card = el("div", "scenario-item");
      card.appendChild(el("strong", "", scen.name));
      card.appendChild(el("div", "", s.summary));
      card.appendChild(
        el(
          "div",
          "item-meta",
          `Frames: ${s.frames_count} (genuine: ${s.genuine_frames_count}, skipped: ${s.motion_skipped_count}) · Entities: ${s.entities_count} · Alerts: ${s.alerts_count}`
        )
      );
      container.appendChild(card);
    } catch {
      // Skip if summary unavailable
    }
  }
  select.value = prevSelected;
}

async function askSecurityQuestion(questionText, scenarioId) {
  const box = document.getElementById("qa-answer-box");
  const askBtn = document.getElementById("qa-ask-btn");
  const sourcePill = document.getElementById("qa-source-pill");

  clearNode(box);
  box.appendChild(el("p", "empty-state", "Retrieving evidence and generating grounded answer..."));
  askBtn.disabled = true;

  try {
    const payload = {
      question: questionText,
      scenario_id: scenarioId || null,
      top_k: 5,
    };
    const res = await fetchJson("/api/qa/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    clearNode(box);
    sourcePill.textContent = res.answer_source;
    box.appendChild(el("div", "", res.answer));

    if (res.provenance_notes && res.provenance_notes.length) {
      box.appendChild(el("div", "item-meta", res.provenance_notes.join(" ")));
    }

    if (res.evidence && res.evidence.length) {
      const evWrap = el("div", "evidence-list");
      evWrap.appendChild(el("strong", "", "Evidence References"));
      res.evidence.forEach((ev) => {
        const row = el(
          "div",
          "evidence-item",
          `[${ev.record_type}:${ev.record_id}] ${ev.sim_timestamp || ""} · ${ev.zone || ""} (${ev.provenance || "n/a"}) — ${ev.summary}`
        );
        evWrap.appendChild(row);
      });
      box.appendChild(evWrap);
    }
  } catch (err) {
    clearNode(box);
    box.appendChild(el("p", "empty-state", `Q&A failed: ${err.message}`));
  } finally {
    askBtn.disabled = false;
  }
}

async function loadScenarios() {
  const container = document.getElementById("scenarios-list");
  clearNode(container);

  const data = await fetchJson("/api/scenarios");
  if (!data.scenarios.length) {
    container.appendChild(el("p", "empty-state", "No scenarios found."));
    await loadScenarioSummaries([]);
    return;
  }
  await loadScenarioSummaries(data.scenarios);

  data.scenarios.forEach((scen) => {
    const item = el("div", "scenario-item");
    const top = el("div", "item-top");

    const info = el("div");
    info.appendChild(el("strong", "", scen.name));
    info.appendChild(el("div", "item-meta", scen.description));
    info.appendChild(
      el(
        "div",
        "item-meta",
        `ID: ${scen.scenario_id} · Frames: ${scen.frames_indexed}/${scen.frame_count_defined} · Entities: ${scen.entities_registered} · Alerts: ${scen.alerts_count}`
      )
    );

    const actions = el("div");
    const btn = el("button", "btn btn-primary", scen.processed ? "Processed" : "Process Scenario");
    btn.type = "button";
    const isBusy = state.processingScenarios.has(scen.scenario_id);
    if (isBusy) {
      btn.disabled = true;
      btn.textContent = "Processing...";
    }

    btn.addEventListener("click", async () => {
      if (state.processingScenarios.has(scen.scenario_id)) return;
      state.processingScenarios.add(scen.scenario_id);
      btn.disabled = true;
      btn.textContent = "Processing...";
      hideBanner();
      try {
        const res = await fetchJson(
          `/api/scenarios/${encodeURIComponent(scen.scenario_id)}/process`,
          { method: "POST" }
        );
        showBanner(
          `Scenario '${scen.name}' ${res.status}: ${res.frames_indexed} frames, ${res.entities_registered} entities, ${res.alerts_generated} alerts.`,
          "success"
        );
        await refreshAll();
      } catch (err) {
        showBanner(`Failed to process scenario: ${err.message}`, "error");
      } finally {
        state.processingScenarios.delete(scen.scenario_id);
        await loadScenarios();
      }
    });

    actions.appendChild(btn);
    top.appendChild(info);
    top.appendChild(actions);
    item.appendChild(top);
    container.appendChild(item);
  });
}

async function loadAlerts() {
  const container = document.getElementById("alerts-list");
  clearNode(container);

  const sev = document.getElementById("filter-alert-severity").value;
  const statusVal = document.getElementById("filter-alert-status").value;
  const params = new URLSearchParams();
  if (sev) params.set("severity", sev);
  if (statusVal) params.set("status", statusVal);

  const data = await fetchJson(`/api/alerts?${params.toString()}`);
  if (!data.alerts.length) {
    container.appendChild(el("p", "empty-state", "No security alerts match the current filters."));
    return;
  }

  data.alerts.forEach((alert) => {
    const item = el("div", "alert-item");
    const top = el("div", "item-top");

    const left = el("div");
    const badges = el("div", "filters-inline");
    badges.appendChild(el("span", severityClass(alert.severity), alert.severity));
    badges.appendChild(el("span", "pill pill-muted", alert.status));
    badges.appendChild(el("span", provenanceClass(alert.provenance), alert.provenance));
    left.appendChild(badges);

    left.appendChild(el("strong", "", alert.title || alert.rule_triggered));
    left.appendChild(el("div", "item-meta", alert.explanation || alert.alert_message));
    left.appendChild(
      el(
        "div",
        "item-meta",
        `Time: ${alert.sim_timestamp} · Zone: ${alert.zone} · Entity: ${alert.entity_id || "N/A"} · Rule: ${alert.rule_triggered}`
      )
    );
    left.appendChild(el("div", "item-meta", `Action: ${alert.drone_recommendation}`));

    const right = el("div", "filters-inline");
    const evBtn = el("button", "btn btn-secondary", "Evidence");
    evBtn.type = "button";
    evBtn.addEventListener("click", () => openEvidenceModal(alert.alert_id));
    right.appendChild(evBtn);

    if (alert.status === "OPEN") {
      const ackBtn = el("button", "btn btn-primary", "Acknowledge");
      ackBtn.type = "button";
      ackBtn.addEventListener("click", async () => {
        try {
          await fetchJson(`/api/alerts/${encodeURIComponent(alert.alert_id)}/acknowledge`, {
            method: "POST",
          });
          await refreshAll();
        } catch (err) {
          showBanner(`Error acknowledging alert: ${err.message}`, "error");
        }
      });
      right.appendChild(ackBtn);
    }

    if (alert.status !== "RESOLVED") {
      const resBtn = el("button", "btn btn-secondary", "Resolve");
      resBtn.type = "button";
      resBtn.addEventListener("click", async () => {
        try {
          await fetchJson(`/api/alerts/${encodeURIComponent(alert.alert_id)}/resolve`, {
            method: "POST",
          });
          await refreshAll();
        } catch (err) {
          showBanner(`Error resolving alert: ${err.message}`, "error");
        }
      });
      right.appendChild(resBtn);
    }

    top.appendChild(left);
    top.appendChild(right);
    item.appendChild(top);
    container.appendChild(item);
  });
}

async function openEvidenceModal(alertId) {
  const modal = document.getElementById("evidence-modal");
  const body = document.getElementById("evidence-modal-body");
  clearNode(body);
  body.appendChild(el("p", "empty-state", "Loading evidence..."));
  modal.classList.remove("hidden");

  try {
    const data = await fetchJson(`/api/alerts/${encodeURIComponent(alertId)}/evidence`);
    clearNode(body);
    body.appendChild(
      el("p", "", `${data.alert.title || data.alert.rule_triggered} (${data.alert.alert_id})`)
    );
    if (!data.evidence_frames.length) {
      body.appendChild(el("p", "empty-state", "No evidence frames linked."));
      return;
    }
    data.evidence_frames.forEach((fr) => {
      const card = el("div", "scenario-item");
      card.appendChild(
        el(
          "strong",
          "",
          `Frame #${fr.frame_index} · ${fr.sim_timestamp} · ${fr.zone}`
        )
      );
      card.appendChild(el("div", "item-meta", `Provenance: ${fr.state_source} · Motion: ${fr.motion_score}`));
      card.appendChild(el("div", "item-meta", fr.raw_description || "No description"));
      body.appendChild(card);
    });
  } catch (err) {
    clearNode(body);
    body.appendChild(el("p", "empty-state", `Failed to load evidence: ${err.message}`));
  }
}

async function loadFrames() {
  const grid = document.getElementById("frames-grid");
  clearNode(grid);

  const params = new URLSearchParams();
  const cat = document.getElementById("filter-frame-category").value;
  const zone = document.getElementById("filter-frame-zone").value.trim();
  const entityId = document.getElementById("filter-frame-entity").value.trim();
  const startTs = document.getElementById("filter-frame-start").value.trim();
  const endTs = document.getElementById("filter-frame-end").value.trim();
  const prov = document.getElementById("filter-frame-provenance").value;

  if (cat) params.set("category", cat);
  if (zone) params.set("zone", zone);
  if (entityId) params.set("entity_id", entityId);
  if (startTs) params.set("start_ts", startTs);
  if (endTs) params.set("end_ts", endTs);
  if (prov) params.set("state_source", prov);

  const data = await fetchJson(`/api/frames?${params.toString()}`);
  if (!data.frames.length) {
    grid.appendChild(el("p", "empty-state", "No frames match the current filters."));
    return;
  }

  data.frames.forEach((fr) => {
    const card = el("div", "frame-card");
    if (fr.thumbnail_url) {
      const img = document.createElement("img");
      img.className = "frame-thumb";
      img.src = fr.thumbnail_url;
      img.alt = `Frame ${fr.frame_index} at ${fr.zone}`;
      img.addEventListener("error", () => {
        const placeholder = el("div", "frame-placeholder", "Thumbnail unavailable");
        img.replaceWith(placeholder);
      });
      card.appendChild(img);
    } else {
      card.appendChild(el("div", "frame-placeholder", "Text / Simulated Frame (No Image)"));
    }

    const body = el("div", "frame-body");
    const top = el("div", "item-top");
    top.appendChild(el("strong", "", `${fr.sim_timestamp} · ${fr.zone}`));
    top.appendChild(el("span", provenanceClass(fr.state_source), fr.state_source));
    body.appendChild(top);

    body.appendChild(
      el("div", "item-meta", `Scenario: ${fr.scenario_id} · #${fr.frame_index} · Motion: ${fr.motion_score}`)
    );
    body.appendChild(el("div", "", fr.raw_description || "No description recorded."));

    const objs = (fr.objects || [])
      .map((o) => `${o.category}: ${o.canonical_description}`)
      .join("; ");
    if (objs) {
      body.appendChild(el("div", "item-meta", `Objects: ${objs}`));
    }
    card.appendChild(body);
    grid.appendChild(card);
  });
}

async function loadEntities() {
  const container = document.getElementById("entities-list");
  clearNode(container);

  const data = await fetchJson("/api/entities");
  if (!data.entities.length) {
    container.appendChild(el("p", "empty-state", "No entities registered yet."));
    return;
  }

  data.entities.forEach((ent) => {
    const item = el("div", "entity-item");
    const top = el("div", "item-top");
    top.appendChild(el("strong", "", `${ent.entity_id} (${ent.category})`));
    top.appendChild(el("span", provenanceClass(ent.identity_source), ent.identity_source));
    item.appendChild(top);

    item.appendChild(el("div", "", ent.canonical_description));
    item.appendChild(
      el(
        "div",
        "item-meta",
        `First: ${ent.first_seen_ts} · Last: ${ent.last_seen_ts} · Visits: ${ent.visit_count} · Zones: ${(ent.zones_visited || []).join(", ")}`
      )
    );
    container.appendChild(item);
  });
}

async function loadBaselines() {
  const container = document.getElementById("baselines-list");
  clearNode(container);

  const data = await fetchJson("/api/baselines");
  if (!data.baselines.length) {
    container.appendChild(el("p", "empty-state", "No patrol baselines configured."));
    return;
  }

  data.baselines.forEach((bl) => {
    const item = el("div", "baseline-item");
    const allowed = bl.allowed_categories.length
      ? bl.allowed_categories.join(", ")
      : "none (zero activity expected)";
    item.appendChild(
      el("strong", "", `${bl.zone} (${bl.day_of_week}, ${bl.hour_start}:00–${bl.hour_end}:59)`)
    );
    item.appendChild(el("div", "item-meta", `Allowed: ${allowed} · Max dwell: ${bl.max_dwell_sec}s`));
    if (bl.baseline_notes) {
      item.appendChild(el("div", "item-meta", bl.baseline_notes));
    }
    container.appendChild(item);
  });
}

async function refreshAll() {
  try {
    await Promise.all([
      loadHealth(),
      loadSummary(),
      loadScenarios(),
      loadAlerts(),
      loadFrames(),
      loadEntities(),
      loadBaselines(),
    ]);
  } catch (err) {
    showBanner(`Dashboard refresh error: ${err.message}`, "error");
  }
}

document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("refresh-all-btn").addEventListener("click", refreshAll);

  document.getElementById("reset-demo-btn").addEventListener("click", async () => {
    if (!window.confirm("Reset all demo scenarios, frames, alerts, and baselines?")) {
      return;
    }
    const btn = document.getElementById("reset-demo-btn");
    btn.disabled = true;
    btn.textContent = "Resetting...";
    hideBanner();
    try {
      const res = await fetchJson("/api/demo/reset", { method: "POST" });
      const qaBox = document.getElementById("qa-answer-box");
      clearNode(qaBox);
      qaBox.appendChild(
        el("p", "empty-state", "Ask a question to inspect grounded patrol evidence.")
      );
      showBanner(res.message || "Demo data reset successfully.", "success");
      await refreshAll();
    } catch (err) {
      showBanner(`Failed to reset demo data: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Reset Demo";
    }
  });

  document.getElementById("filter-alert-severity").addEventListener("change", loadAlerts);
  document.getElementById("filter-alert-status").addEventListener("change", loadAlerts);

  document.getElementById("frame-filter-form").addEventListener("submit", (e) => {
    e.preventDefault();
    loadFrames();
  });

  document.getElementById("reset-frame-filters").addEventListener("click", () => {
    document.getElementById("frame-filter-form").reset();
    loadFrames();
  });

  document.getElementById("baseline-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideBanner();
    const allowedRaw = document.getElementById("bl-allowed").value.trim();
    const allowed = allowedRaw
      ? allowedRaw.split(",").map((s) => s.trim()).filter(Boolean)
      : [];
    const payload = {
      zone: document.getElementById("bl-zone").value.trim(),
      day_of_week: document.getElementById("bl-day").value.trim() || "ALL",
      hour_start: Number(document.getElementById("bl-hour-start").value),
      hour_end: Number(document.getElementById("bl-hour-end").value),
      allowed_categories: allowed,
      max_dwell_sec: Number(document.getElementById("bl-dwell").value),
      baseline_notes: document.getElementById("bl-notes").value.trim(),
    };
    try {
      await fetchJson("/api/baselines", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      showBanner(`Saved patrol baseline for '${payload.zone}'.`, "success");
      await loadBaselines();
    } catch (err) {
      showBanner(`Failed to save baseline: ${err.message}`, "error");
    }
  });

  document.getElementById("close-evidence-btn").addEventListener("click", () => {
    document.getElementById("evidence-modal").classList.add("hidden");
  });

  document.getElementById("qa-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = document.getElementById("qa-question-input").value.trim();
    const sid = document.getElementById("qa-scenario-select").value;
    if (!q) return;
    await askSecurityQuestion(q, sid);
  });

  document.querySelectorAll(".qa-chip").forEach((chip) => {
    chip.addEventListener("click", async () => {
      const q = chip.getAttribute("data-q") || "";
      document.getElementById("qa-question-input").value = q;
      const sid = document.getElementById("qa-scenario-select").value;
      await askSecurityQuestion(q, sid);
    });
  });

  refreshAll();
});
