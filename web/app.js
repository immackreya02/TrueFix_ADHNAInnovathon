/* TrueFix GCS — Offline Aerospace Frontend (zero external dependencies) */

(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const shell = $("appShell");
  const mapCanvas = $("mapCanvas");
  const mapCtx = mapCanvas.getContext("2d");
  const resCanvas = $("residualCanvas");
  const resCtx = resCanvas.getContext("2d");
  const matchPreview = $("matchPreview");

  const state = {
    meta: null,
    snap: null,
    mapImg: new Image(),
    mapLoaded: false,
    riskImg: new Image(),
    riskLoaded: false,
    showRiskMap: false,
    ws: null,
    wsConnected: false,
    // Camera view in full-map pixel coordinates
    camX: 896,
    camY: 640,
    zoom: 1.0,
    follow: true,
    dragging: false,
    dragMode: "pan", // "pan" | "gps"
    lastGpsDragMs: 0,
    dragStartX: 0,
    dragStartY: 0,
    camStartX: 0,
    camStartY: 0,
    pointerMoved: false,
    // Manual keyboard steering
    keysDown: new Set(),
    lastSteerSent: "",
    // Guided demo state
    demoOpen: false,
    demoStep: 0,
    feedbackTimer: null,
    theme: localStorage.getItem("truefix-theme") === "light" ? "light" : "dark",
  };

  function isLight() {
    return state.theme === "light";
  }

  function applyTheme(theme) {
    state.theme = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", state.theme);
    localStorage.setItem("truefix-theme", state.theme);
    const sun = $("themeIconSun");
    const moon = $("themeIconMoon");
    if (sun && moon) {
      sun.style.display = state.theme === "dark" ? "block" : "none";
      moon.style.display = state.theme === "light" ? "block" : "none";
    }
    // Redraw benchmark latency bar chart immediately if Benchmarks view is open
    if ($("benchOverlay") && $("benchOverlay").classList.contains("open") && state.lastBenchScenarios) {
      drawBenchChart(state.lastBenchScenarios);
    }
  }

  function showFeedback(text) {
    const el = $("actionFeedback");
    if (!el) return;
    el.textContent = text;
    if (state.feedbackTimer) clearTimeout(state.feedbackTimer);
    state.feedbackTimer = setTimeout(() => {
      el.textContent = "";
    }, 5500);
  }

  const ATTACK_FEEDBACK = {
    JUMP: "Simulated sudden GPS displacement (+120 m) triggered — watching detector response.",
    SLOW_DRIFT: "Simulated gradual GPS drift (3.5 m/s) started — monitoring residual growth.",
    BLACKOUT: "Simulated GPS signal unavailability active — monitoring anomaly detector.",
    JAM_NOISE: "Simulated high-noise GPS measurements active — watching residual variance.",
    NONE: "Simulated disturbance cleared — monitoring GPS consistency recovery.",
  };

  const DEMO_STEPS = [
    {
      title: "Step 1 — Normal Simulated Navigation",
      text: "The simulated drone patrols over the offline satellite map. TrueFix matches downward imagery against the map to maintain an independent visual estimate (green chevron).",
      actionLabel: "Reset to Normal",
      onAction: () => {
        postJSON("/api/control", { action: "reset" });
        showFeedback("Simulation reset to normal navigation.");
      },
      live: (s) => {
        if (!s) return "Waiting for telemetry stream…";
        return `State: ${s.status.state} | Match: ${s.inliers} inliers | Est. error (sim): ${s.positions.ekf_true_err_m.toFixed(2)} m`;
      },
    },
    {
      title: "Step 2 — GPS Jump Injection",
      text: "Inject a simulated +120 m GPS jump (software only, no RF signals). Watch the red X marker shift away while the independent green TrueFix estimate stays anchored on terrain.",
      actionLabel: "Inject Jump +120m",
      onAction: () => {
        postJSON("/api/attack", { mode: "JUMP" });
        showFeedback(ATTACK_FEEDBACK.JUMP);
      },
      live: (s) => {
        if (!s) return "Waiting for telemetry stream…";
        const err = s.status.error_m != null ? `${s.status.error_m.toFixed(1)} m` : "NO FIX";
        return `Injected mode: ${s.attack_mode} | GPS discrepancy: ${err}`;
      },
    },
    {
      title: "Step 3 — GPS Discrepancy Increase",
      text: "Compare the red GPS marker with the green estimate and dashed tether line. Discrepancy (m) measures raw separation between reported GPS and the independent estimate.",
      actionLabel: null,
      live: (s) => {
        if (!s) return "Waiting for telemetry stream…";
        const err = s.status.error_m != null ? `${s.status.error_m.toFixed(1)} m` : "NO FIX";
        return `Discrepancy: ${err} | Visual source: ${s.visual_source} | Sim error: ${s.positions.ekf_true_err_m.toFixed(2)} m`;
      },
    },
    {
      title: "Step 4 — Statistical Anomaly Detection",
      text: "The Mahalanobis residual (σ) normalizes discrepancy by filter + nominal GPS uncertainty. Hysteresis requires consecutive hits above 3.2σ (SUSPECT) and 5.0σ (GPS_COMPROMISED).",
      actionLabel: null,
      live: (s) => {
        if (!s) return "Waiting for telemetry stream…";
        const sig = s.status.mahalanobis_sigma != null ? `${s.status.mahalanobis_sigma.toFixed(2)} σ` : "NO FIX";
        return `Residual: ${sig} | State: ${s.status.state} | Reason: ${s.status.alert_reason}`;
      },
    },
    {
      title: "Step 5 — Compromised GPS Classification",
      text: "After persistent high residuals, GPS is excluded from integrity trust, a MAVLink alert packet is emitted, and an incident JSON with a SHA-256 integrity digest is recorded.",
      actionLabel: "Trigger Jump If Needed",
      onAction: () => {
        postJSON("/api/attack", { mode: "JUMP" });
        showFeedback(ATTACK_FEEDBACK.JUMP);
      },
      live: (s) => {
        if (!s) return "Waiting for telemetry stream…";
        if (s.status.state === "GPS_COMPROMISED") {
          const lat = s.status.detect_latency_s != null ? `${s.status.detect_latency_s.toFixed(2)} s` : "active";
          return `Confirmed: GPS_COMPROMISED (${s.status.alert_reason}) • Latency: ${lat}`;
        }
        return `Currently ${s.status.state} — waiting for detector hysteresis confirmation.`;
      },
    },
    {
      title: "Step 6 — Disturbance Removal",
      text: "Clear the simulated disturbance so incoming GPS coordinates return close to the true ground path while the detector tracks consecutive clean samples.",
      actionLabel: "Clear Attack",
      onAction: () => {
        postJSON("/api/attack", { mode: "NONE" });
        showFeedback(ATTACK_FEEDBACK.NONE);
      },
      live: (s) => {
        if (!s) return "Waiting for telemetry stream…";
        const sig = s.status.mahalanobis_sigma != null ? `${s.status.mahalanobis_sigma.toFixed(2)} σ` : "NO FIX";
        return `Injected mode: ${s.attack_mode} | State: ${s.status.state} | Residual: ${sig}`;
      },
    },
    {
      title: "Step 7 — Recovery Monitoring & Export",
      text: "The detector enters RECOVERY until enough consecutive clean samples return state to NORMAL. You can also download the SHA-256 integrity-digested incident JSON.",
      actionLabel: "Download Incident JSON",
      onAction: () => {
        if (state.snap && state.snap.has_incident) {
          window.location.href = "/api/incident/export";
          showFeedback("Downloading incident JSON (with SHA-256 integrity digest).");
        } else {
          showFeedback("No incident recorded yet — complete Step 5 first.");
        }
      },
      live: (s) => {
        if (!s) return "Waiting for telemetry stream…";
        const inc = s.has_incident ? `Incident ready: ${s.incident_id}` : "No incident recorded yet.";
        return `State: ${s.status.state} (${s.status.alert_reason}) | ${inc}`;
      },
    },
  ];

  function renderDemoCard() {
    const step = DEMO_STEPS[state.demoStep];
    $("demoStepCount").textContent = `${state.demoStep + 1} / ${DEMO_STEPS.length}`;
    $("demoTitle").textContent = step.title;
    $("demoText").textContent = step.text;
    $("demoLive").textContent = step.live(state.snap);
    const btn = $("btnDemoAction");
    if (step.actionLabel) {
      btn.style.display = "inline-block";
      btn.textContent = step.actionLabel;
      btn.onclick = step.onAction;
    } else {
      btn.style.display = "none";
    }
    $("btnDemoPrev").disabled = state.demoStep === 0;
    $("btnDemoNext").disabled = state.demoStep === DEMO_STEPS.length - 1;
  }

  /* ---------- Utilities ---------- */
  function resizeCanvasHiDPI(canvas, ctx) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.max(1, Math.round(rect.width * dpr));
    const targetH = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { w: rect.width, h: rect.height };
  }

  async function postJSON(url, body) {
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      return await res.json();
    } catch (err) {
      console.error("API error:", url, err);
      return null;
    }
  }

  function mapToScreen(pxX, pxY, vw, vh) {
    return [
      vw / 2 + (pxX - state.camX) * state.zoom,
      vh / 2 + (pxY - state.camY) * state.zoom,
    ];
  }

  function screenToMap(sx, sy, vw, vh) {
    return [
      state.camX + (sx - vw / 2) / state.zoom,
      state.camY + (sy - vh / 2) / state.zoom,
    ];
  }

  function fitMap() {
    if (!state.meta) return;
    const rect = mapCanvas.getBoundingClientRect();
    const mw = state.meta.map.width_px;
    const mh = state.meta.map.height_px;
    const pad = 0.94;
    state.zoom = Math.min((rect.width * pad) / mw, (rect.height * pad) / mh);
    state.camX = mw / 2;
    state.camY = mh / 2;
    state.follow = false;
    $("btnFollow").classList.remove("active");
  }

  /* ---------- Init ---------- */
  async function init() {
    applyTheme(state.theme);
    const metaRes = await fetch("/api/meta");
    state.meta = await metaRes.json();

    const mapName = (state.meta.map.name || "OFFLINE SECTOR").replace(/\s*Offline Satellite Mosaic\s*/i, "").trim() || "OFFLINE SECTOR";
    $("sectorLabel").textContent = `${mapName.toUpperCase()} • ${state.meta.map.meters_per_px.toFixed(2)} m/px`;
    $("mavTargetLabel").textContent = state.meta.mavlink_target;

    state.mapImg.onload = () => {
      state.mapLoaded = true;
      const rect = mapCanvas.getBoundingClientRect();
      state.camX = state.meta.map.width_px / 2;
      state.camY = state.meta.map.height_px / 2;
      state.zoom = Math.max(
        0.95,
        Math.min(rect.width / state.meta.map.width_px, rect.height / state.meta.map.height_px) * 1.15
      );
    };
    state.mapImg.src = "/assets/map.png";
    state.riskImg.onload = () => {
      state.riskLoaded = true;
    };
    state.riskImg.src = "/assets/terrain_risk_overlay.png";

    if (state.meta.terrain_risk) {
      $("riskSafePct").textContent = `${state.meta.terrain_risk.safe_pct.toFixed(0)}%`;
      $("riskCautionPct").textContent = `${state.meta.terrain_risk.caution_pct.toFixed(0)}%`;
      $("riskBlindPct").textContent = `${state.meta.terrain_risk.blind_spot_pct.toFixed(0)}%`;
    }

    bindEvents();
    connectWS();
    requestAnimationFrame(renderLoop);
  }

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws`);
    state.ws = ws;

    ws.onopen = () => {
      state.wsConnected = true;
      $("wsDot").classList.add("live");
    };
    ws.onmessage = (ev) => {
      const snap = JSON.parse(ev.data);
      state.snap = snap;
      updateDOM(snap);
    };
    ws.onclose = () => {
      state.wsConnected = false;
      $("wsDot").classList.remove("live");
      setTimeout(connectWS, 1200);
    };
    ws.onerror = () => ws.close();
  }

  /* ---------- DOM Telemetry Update ---------- */
  function updateDOM(s) {
    const st = s.status;

    shell.classList.remove("state-normal", "state-suspect", "state-compromised", "state-recovery");
    if (st.state === "GPS_COMPROMISED") {
      shell.classList.add("state-compromised");
      $("integrityText").textContent = "GPS Compromised";
    } else if (st.state === "RECOVERY") {
      shell.classList.add("state-recovery");
      $("integrityText").textContent = "Recovery";
    } else if (st.state === "SUSPECT") {
      shell.classList.add("state-suspect");
      $("integrityText").textContent = "Suspect GPS";
    } else {
      shell.classList.add("state-normal");
      $("integrityText").textContent = "Normal";
    }

    $("navModeTag").textContent = st.nav_mode;
    $("fpsValue").textContent = s.fps.toFixed(1);

    // Human-readable system status description
    const descEl = $("statusDesc");
    if (st.state === "GPS_COMPROMISED") {
      descEl.textContent =
        st.alert_reason === "GPS_BLACKOUT"
          ? "GPS signal unavailable — excluded from trust while visual estimate continues."
          : "Persistent GPS anomaly detected — excluded from trust.";
    } else if (st.state === "RECOVERY") {
      descEl.textContent = "Monitoring GPS consistency after the disturbance before returning to Normal.";
    } else if (st.alert_reason === "VISUAL_DEGRADED") {
      descEl.textContent = "Visual uncertainty is elevated — holding off on blaming GPS.";
    } else if (st.state === "SUSPECT") {
      descEl.textContent = "Unusual GPS discrepancy detected — continuing to monitor.";
    } else {
      descEl.textContent = "GPS measurements match the independent visual estimate.";
    }

    // Restrained alert toast
    const banner = $("alertBanner");
    if (st.state === "GPS_COMPROMISED") {
      banner.classList.add("visible");
      $("alertBannerText").textContent =
        st.alert_reason === "GPS_BLACKOUT"
          ? "GNSS signal lost — GPS excluded from trust"
          : "GNSS anomaly detected — GPS excluded from trust";
      $("detectLatencyTag").textContent =
        st.detect_latency_s != null ? `Caught in ${st.detect_latency_s.toFixed(2)}s` : "Monitoring";
    } else {
      banner.classList.remove("visible");
    }

    // HUD coords
    $("hudLat").textContent = s.positions.est_lat.toFixed(5);
    $("hudLon").textContent = s.positions.est_lon.toFixed(5);
    $("hudHdg").textContent = `${Math.round(s.heading_deg)}°`;
    $("hudAlt").textContent = `${s.altitude_m.toFixed(0)}m`;

    // Visual preview
    if (s.preview_b64) {
      matchPreview.src = `data:image/jpeg;base64,${s.preview_b64}`;
    }

    const srcBadge = $("visualSourceBadge");
    srcBadge.className = "src-badge";
    if (s.visual_source === "MAP_LOCK") {
      srcBadge.textContent = "Map Lock";
    } else if (s.visual_source === "OPTICAL_FLOW") {
      srcBadge.textContent = "Optical Flow";
      srcBadge.classList.add("flow");
    } else {
      srcBadge.textContent = "Coasting";
      srcBadge.classList.add("coast");
    }

    $("inlierText").textContent = `${s.inliers} inliers · ${s.matcher_latency_ms.toFixed(0)} ms`;
    const confPct = Math.round(s.confidence * 100);
    $("confText").textContent = `Q:${s.confidence.toFixed(2)}`;
    const fill = $("confFill");
    fill.style.width = `${confPct}%`;
    fill.style.background = confPct >= 50 ? "#34b876" : confPct >= 20 ? "#e09f3e" : "#e05252";

    // Chart readout
    $("chartPeakLabel").textContent =
      st.mahalanobis_sigma != null ? `${st.mahalanobis_sigma.toFixed(2)} σ` : "No fix";
    $("chartPeakLabel").style.color =
      st.state === "GPS_COMPROMISED"
        ? isLight() ? "#b02222" : "#f07676"
        : st.state === "SUSPECT"
        ? isLight() ? "#965b0b" : "#f0b85e"
        : isLight() ? "#111827" : "#f3f4f6";

    // Hero KPIs
    const gpsErrEl = $("kpiGpsErr");
    if (st.error_m == null || s.positions.gps_px === null) {
      gpsErrEl.innerHTML = `No fix`;
      gpsErrEl.className = "hero-val crit";
    } else {
      gpsErrEl.innerHTML = `${st.error_m.toFixed(1)}<span class="kpi-unit">m</span>`;
      gpsErrEl.className =
        st.state === "GPS_COMPROMISED" ? "hero-val crit" : st.state === "SUSPECT" ? "hero-val warn" : "hero-val ok";
    }

    const sigEl = $("kpiSigma");
    const sigHint = $("kpiSigmaHint");
    if (st.mahalanobis_sigma == null) {
      sigEl.innerHTML = `N/A`;
      sigEl.className = "hero-val crit";
      sigHint.textContent = "Signal absent";
    } else {
      sigEl.innerHTML = `${st.mahalanobis_sigma.toFixed(2)}<span class="kpi-unit">σ</span>`;
      sigEl.className =
        st.state === "GPS_COMPROMISED" ? "hero-val crit" : st.state === "SUSPECT" ? "hero-val warn" : "hero-val ok";
      const susp = s.thresholds.suspect_sigma;
      const comp = s.thresholds.compromised_sigma;
      if (st.mahalanobis_sigma >= comp) {
        sigHint.textContent = `Above ${comp.toFixed(1)}σ anomaly`;
      } else if (st.mahalanobis_sigma >= susp) {
        sigHint.textContent = `Above ${susp.toFixed(1)}σ warning`;
      } else {
        sigHint.textContent = "Within thresholds";
      }
    }

    const ekfEl = $("kpiEkfErr");
    ekfEl.textContent = `${s.positions.ekf_true_err_m.toFixed(2)} m`;
    ekfEl.className = s.positions.ekf_true_err_m < 6 ? "sub-val ok" : "sub-val warn";

    $("kpiTrackers").textContent = `${s.flow_points} / ${s.inliers}`;
    const tr = s.terrain_risk;
    if (tr) {
      const trEl = $("kpiTerrain");
      const label = tr.zone === "SAFE" ? "High" : tr.zone === "CAUTION" ? "Mod" : "Low";
      trEl.textContent = `${label} · ${tr.score.toFixed(2)}`;
      trEl.className = `sub-val ${tr.zone === "SAFE" ? "ok" : tr.zone === "CAUTION" ? "warn" : "crit"}`;
    }
    const latSuffix = st.detect_latency_s != null ? ` (${st.detect_latency_s.toFixed(2)}s)` : "";
    $("kpiReason").textContent = `${st.alert_reason}${latSuffix}`;
    $("kpiReasonHint").textContent =
      st.detect_latency_s != null ? `Detected in ${st.detect_latency_s.toFixed(2)} s` : "";

    $("attackStatusLabel").textContent = s.attack_mode === "NONE" ? "Sim: None" : `Sim: ${s.attack_mode}`;
    $("attackStatusLabel").style.color = s.attack_mode === "NONE" ? (isLight() ? "#6b7280" : "#6e7582") : (isLight() ? "#b02222" : "#f07676");
    $("btnExportIncident").classList.toggle("visible", Boolean(s.has_incident));

    if (state.demoOpen) {
      renderDemoCard();
    }

    // Highlight active controls
    document.querySelectorAll("[data-attack]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.attack === s.attack_mode);
    });
    $("btnAlgoOrb").classList.toggle("active", s.matcher_algo === "orb");
    $("btnAlgoSift").classList.toggle("active", s.matcher_algo === "sift");
    $("btnBlurTest").classList.toggle("active", s.blur_test);
    $("btnPause").textContent = s.paused ? "Resume" : "Pause";
    $("btnPause").classList.toggle("active-blue", s.paused);
    if ($("btnDemoPause")) {
      $("btnDemoPause").textContent = s.paused ? "Resume" : "Pause";
    }
    $("btnSpeed").textContent = `${s.speed_mult}×`;

    // MAVLink drawer logs
    if ($("mavDrawer").classList.contains("open")) {
      const list = $("mavLogList");
      const rows = (s.mavlink_logs || [])
        .slice()
        .reverse()
        .map((m) => {
          const d = new Date(m.ts * 1000);
          const hh = d.toTimeString().slice(0, 8);
          return `<div class="mav-row">
            <span class="mav-time">${hh}</span>
            <span class="mav-type ${m.severity}">${m.type}</span>
            <span class="mav-msg" title="${m.summary}">${m.summary}</span>
          </div>`;
        })
        .join("");
      list.innerHTML = rows || `<div class="mav-time">Waiting for MAVLink frames…</div>`;
    }
  }

  /* ---------- Canvas Render Loop ---------- */
  function renderLoop() {
    drawMap();
    drawResidualChart();
    requestAnimationFrame(renderLoop);
  }

  function drawPolyline(ctx, pts, vw, vh, color, width, dash = []) {
    if (!pts || pts.length < 2) return;
    ctx.save();
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.setLineDash(dash);
    const [x0, y0] = mapToScreen(pts[0][0], pts[0][1], vw, vh);
    ctx.moveTo(x0, y0);
    for (let i = 1; i < pts.length; i++) {
      const [xi, yi] = mapToScreen(pts[i][0], pts[i][1], vw, vh);
      ctx.lineTo(xi, yi);
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawMap() {
    const { w: vw, h: vh } = resizeCanvasHiDPI(mapCanvas, mapCtx);
    const ctx = mapCtx;

    ctx.fillStyle = isLight() ? "#e8eaee" : "#0b0c0e";
    ctx.fillRect(0, 0, vw, vh);

    if (!state.meta || !state.mapLoaded) {
      ctx.fillStyle = isLight() ? "#4b5563" : "#6e7582";
      ctx.font = "12px Segoe UI, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Loading offline satellite map…", vw / 2, vh / 2);
      return;
    }

    const s = state.snap;
    if (state.follow && s && s.positions && s.positions.est_px) {
      const [tx, ty] = s.positions.est_px;
      state.camX += (tx - state.camX) * 0.14;
      state.camY += (ty - state.camY) * 0.14;
    }

    const mw = state.meta.map.width_px;
    const mh = state.meta.map.height_px;
    const [mx0, my0] = mapToScreen(0, 0, vw, vh);

    // Offline satellite image
    ctx.drawImage(state.mapImg, mx0, my0, mw * state.zoom, mh * state.zoom);

    // Optional pre-flight visual-navigation blind-spot heatmap overlay
    if (state.showRiskMap && state.riskLoaded) {
      ctx.save();
      ctx.drawImage(state.riskImg, mx0, my0, mw * state.zoom, mh * state.zoom);
      ctx.restore();
    }

    // Minimal tint so Virudhunagar imagery remains crisp and vivid
    ctx.fillStyle = "rgba(6, 10, 15, 0.08)";
    ctx.fillRect(mx0, my0, mw * state.zoom, mh * state.zoom);

    // Subtle map boundary hairline
    ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
    ctx.lineWidth = 1;
    ctx.strokeRect(mx0, my0, mw * state.zoom, mh * state.zoom);

    // Subtle tactical grid (~200 m spacing)
    const gridPx = 200 / state.meta.map.meters_per_px;
    ctx.save();
    ctx.strokeStyle = "rgba(230, 237, 243, 0.06)";
    ctx.lineWidth = 1;
    for (let gx = gridPx; gx < mw; gx += gridPx) {
      const [sx] = mapToScreen(gx, 0, vw, vh);
      ctx.beginPath();
      ctx.moveTo(sx, Math.max(0, my0));
      ctx.lineTo(sx, Math.min(vh, my0 + mh * state.zoom));
      ctx.stroke();
    }
    for (let gy = gridPx; gy < mh; gy += gridPx) {
      const [, sy] = mapToScreen(0, gy, vw, vh);
      ctx.beginPath();
      ctx.moveTo(Math.max(0, mx0), sy);
      ctx.lineTo(Math.min(vw, mx0 + mw * state.zoom), sy);
      ctx.stroke();
    }
    ctx.restore();

    // Default patrol loop (very subtle dashed reference)
    if (state.meta.waypoints_px && state.meta.waypoints_px.length > 2) {
      const loop = [...state.meta.waypoints_px, state.meta.waypoints_px[0]];
      drawPolyline(ctx, loop, vw, vh, "rgba(148, 163, 184, 0.22)", 1, [4, 6]);
    }

    if (!s) return;

    // Trails
    drawPolyline(ctx, s.trails.true, vw, vh, "rgba(226, 232, 240, 0.55)", 1.5, [4, 5]);
    drawPolyline(ctx, s.trails.gps, vw, vh, "rgba(239, 68, 68, 0.65)", 1.7, [2, 4]);
    drawPolyline(ctx, s.trails.est, vw, vh, "#34b876", 2.2);

    // Live camera matched footprint quad
    const fp = s.positions.footprint_px;
    if (fp && fp.length === 4) {
      ctx.save();
      ctx.beginPath();
      fp.forEach((p, idx) => {
        const [sx, sy] = mapToScreen(p[0], p[1], vw, vh);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.closePath();
      ctx.fillStyle = "rgba(34, 197, 94, 0.08)";
      ctx.fill();
      ctx.strokeStyle = "rgba(34, 197, 94, 0.85)";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.restore();
    }

    // Manual click-to-fly waypoint target
    if (s.positions.manual_wp_px) {
      const [wx, wy] = mapToScreen(s.positions.manual_wp_px[0], s.positions.manual_wp_px[1], vw, vh);
      const [ex, ey] = mapToScreen(s.positions.est_px[0], s.positions.est_px[1], vw, vh);
      ctx.save();
      ctx.beginPath();
      ctx.setLineDash([5, 5]);
      ctx.strokeStyle = "rgba(56, 189, 248, 0.65)";
      ctx.lineWidth = 1.2;
      ctx.moveTo(ex, ey);
      ctx.lineTo(wx, wy);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.translate(wx, wy);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = "#38bdf8";
      ctx.fillRect(-5, -5, 10, 10);
      ctx.strokeStyle = "#090d12";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(-5, -5, 10, 10);
      ctx.restore();
    }

    // Error tether between Reported GPS and TrueFix estimate
    const [estX, estY] = mapToScreen(s.positions.est_px[0], s.positions.est_px[1], vw, vh);
    if (s.positions.gps_px) {
      const [gpsX, gpsY] = mapToScreen(s.positions.gps_px[0], s.positions.gps_px[1], vw, vh);
      const errM = s.status.error_m;

      if (errM != null && errM > 6) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(estX, estY);
        ctx.lineTo(gpsX, gpsY);
        ctx.strokeStyle = s.status.state === "GPS_COMPROMISED" ? "#ef4444" : "#f59e0b";
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 4]);
        ctx.stroke();
        ctx.setLineDash([]);

        // Midpoint drift pill
        const midX = (estX + gpsX) / 2;
        const midY = (estY + gpsY) / 2;
        const label = `${errM.toFixed(1)} m DRIFT`;
        ctx.font = "bold 11px Consolas, monospace";
        const tw = ctx.measureText(label).width + 12;
        ctx.fillStyle = "#090d12";
        ctx.fillRect(midX - tw / 2, midY - 10, tw, 20);
        ctx.strokeStyle = s.status.state === "GPS_COMPROMISED" ? "#ef4444" : "#f59e0b";
        ctx.lineWidth = 1;
        ctx.strokeRect(midX - tw / 2, midY - 10, tw, 20);
        ctx.fillStyle = "#fff";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, midX, midY);
        ctx.restore();
      }

      // Reported GPS Marker (Red pin + uncertainty circle)
      ctx.save();
      ctx.beginPath();
      ctx.arc(gpsX, gpsY, Math.max(10, (10 / state.meta.map.meters_per_px) * state.zoom), 0, Math.PI * 2);
      ctx.fillStyle = "rgba(239, 68, 68, 0.14)";
      ctx.fill();
      ctx.strokeStyle = "rgba(239, 68, 68, 0.7)";
      ctx.lineWidth = 1.2;
      ctx.stroke();

      // Sharp X crosshair for reported GPS
      ctx.strokeStyle = "#ef4444";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(gpsX - 6, gpsY - 6);
      ctx.lineTo(gpsX + 6, gpsY + 6);
      ctx.moveTo(gpsX + 6, gpsY - 6);
      ctx.lineTo(gpsX - 6, gpsY + 6);
      ctx.stroke();

      ctx.font = "bold 10px Consolas, monospace";
      ctx.fillStyle = "#fca5a5";
      ctx.fillText("GPS", gpsX + 10, gpsY - 8);
      ctx.restore();
    }

    // TrueFix Aircraft Chevron (rotated to heading)
    ctx.save();
    ctx.translate(estX, estY);

    // Subtle pulsing ring when protecting under attack
    if (s.status.state === "GPS_COMPROMISED") {
      const pulse = 18 + Math.sin(performance.now() / 160) * 6;
      ctx.beginPath();
      ctx.arc(0, 0, pulse, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(34, 197, 94, 0.55)";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    ctx.rotate((s.heading_deg * Math.PI) / 180);
    ctx.beginPath();
    ctx.moveTo(13, 0);
    ctx.lineTo(-9, -8);
    ctx.lineTo(-5, 0);
    ctx.lineTo(-9, 8);
    ctx.closePath();
    ctx.fillStyle = "#34b876";
    ctx.fill();
    ctx.strokeStyle = "#0b0c0e";
    ctx.lineWidth = 1.8;
    ctx.stroke();
    ctx.restore();

    // Scale Bar (bottom-left above hints)
    const barMeters = state.zoom >= 1.1 ? 100 : 200;
    const barPx = (barMeters / state.meta.map.meters_per_px) * state.zoom;
    const bx = 18;
    const by = vh - 56;
    ctx.save();
    ctx.strokeStyle = "#e6edf3";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(bx, by - 5);
    ctx.lineTo(bx, by);
    ctx.lineTo(bx + barPx, by);
    ctx.lineTo(bx + barPx, by - 5);
    ctx.stroke();
    ctx.font = "bold 10px Consolas, monospace";
    ctx.fillStyle = "#e6edf3";
    ctx.fillText(`${barMeters} m`, bx + 2, by - 8);
    ctx.restore();

    // Minimal North Arrow (bottom-left above scale bar — completely clear of top status card)
    const nx = 30;
    const ny = vh - 96;
    ctx.save();
    ctx.fillStyle = "rgba(11, 16, 23, 0.88)";
    ctx.strokeStyle = "rgba(148, 163, 184, 0.24)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(nx, ny, 14, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#e6edf3";
    ctx.beginPath();
    ctx.moveTo(nx, ny - 9);
    ctx.lineTo(nx + 4, ny + 3);
    ctx.lineTo(nx, ny);
    ctx.lineTo(nx - 4, ny + 3);
    ctx.closePath();
    ctx.fill();
    ctx.font = "bold 8px Consolas, monospace";
    ctx.textAlign = "center";
    ctx.fillText("N", nx, ny + 11);
    ctx.restore();
  }

  function drawResidualChart() {
    const { w, h } = resizeCanvasHiDPI(resCanvas, resCtx);
    const ctx = resCtx;
    ctx.clearRect(0, 0, w, h);

    const pad = { l: 30, r: 8, t: 10, b: 18 };
    const cw = Math.max(10, w - pad.l - pad.r);
    const ch = Math.max(10, h - pad.t - pad.b);

    const snap = state.snap;
    const hist = snap ? snap.residual_history : [];
    const susp = snap ? snap.thresholds.suspect_sigma : 3.2;
    const comp = snap ? snap.thresholds.compromised_sigma : 5.0;

    let maxY = Math.max(8.5, comp + 3.0);
    for (const p of hist) {
      if (p.sigma != null && p.sigma > maxY) maxY = Math.min(35, Math.ceil(p.sigma + 2));
    }

    const yOf = (val) => pad.t + ch - Math.min(1, Math.max(0, val / maxY)) * ch;

    // Shaded compromise zone above threshold
    const light = isLight();
    const yComp = yOf(comp);
    ctx.fillStyle = light ? "rgba(201, 42, 42, 0.08)" : "rgba(224, 82, 82, 0.09)";
    ctx.fillRect(pad.l, pad.t, cw, Math.max(0, yComp - pad.t));

    // Gridlines & Y labels
    ctx.font = "10px Consolas, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const steps = 4;
    for (let i = 0; i <= steps; i++) {
      const v = (maxY / steps) * i;
      const y = yOf(v);
      ctx.strokeStyle = light ? "rgba(17, 24, 39, 0.09)" : "rgba(255, 255, 255, 0.07)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + cw, y);
      ctx.stroke();
      ctx.fillStyle = light ? "#6b7280" : "#6e7582";
      ctx.fillText(v.toFixed(0), pad.l - 5, y);
    }

    // Threshold lines
    const drawThresh = (val, color, label) => {
      const y = yOf(val);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + cw, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = color;
      ctx.textAlign = "left";
      ctx.fillText(label, pad.l + 4, Math.max(pad.t + 6, y - 6));
      ctx.restore();
    };
    drawThresh(susp, "rgba(245, 158, 11, 0.75)", `SUSPECT ${susp.toFixed(1)}σ`);
    drawThresh(comp, "rgba(239, 68, 68, 0.85)", `ANOMALY ${comp.toFixed(1)}σ`);

    if (hist.length < 2) return;

    const nMax = 120;
    const xOf = (idx) => pad.l + (idx / Math.max(1, nMax - 1)) * cw;
    const startOffset = nMax - hist.length;

    // Shade signal-loss blackout bands explicitly instead of plotting synthetic sigma values
    const colW = Math.max(1.5, cw / nMax);
    ctx.fillStyle = "rgba(239, 68, 68, 0.20)";
    hist.forEach((p, i) => {
      if (p.sigma == null) {
        ctx.fillRect(xOf(startOffset + i) - colW * 0.5, pad.t, colW + 0.5, ch);
      }
    });

    const curState = snap.status.state;
    const lineCol =
      curState === "GPS_COMPROMISED"
        ? light ? "#c92a2a" : "#e05252"
        : curState === "SUSPECT"
        ? light ? "#c07612" : "#e09f3e"
        : curState === "RECOVERY"
        ? light ? "#475569" : "#94a3b8"
        : light ? "#198754" : "#34b876";
    const fillCol =
      curState === "GPS_COMPROMISED"
        ? "rgba(224,82,82,0.14)"
        : curState === "SUSPECT"
        ? "rgba(224,159,62,0.13)"
        : curState === "RECOVERY"
        ? "rgba(148,163,184,0.14)"
        : "rgba(52,184,118,0.13)";

    // Soft area fill under valid residual segments
    ctx.save();
    const baseY = pad.t + ch;
    let segStart = -1;
    const flushFill = (endIdx) => {
      if (segStart < 0 || endIdx - segStart < 1) return;
      ctx.beginPath();
      ctx.moveTo(xOf(startOffset + segStart), baseY);
      for (let k = segStart; k <= endIdx; k++) {
        ctx.lineTo(xOf(startOffset + k), yOf(hist[k].sigma));
      }
      ctx.lineTo(xOf(startOffset + endIdx), baseY);
      ctx.closePath();
      ctx.fillStyle = fillCol;
      ctx.fill();
      segStart = -1;
    };
    hist.forEach((p, i) => {
      if (p.sigma == null) {
        flushFill(i - 1);
      } else if (segStart < 0) {
        segStart = i;
      }
    });
    flushFill(hist.length - 1);

    // Raw sigma line (breaks cleanly across null blackout gaps)
    ctx.beginPath();
    let drawing = false;
    hist.forEach((p, i) => {
      if (p.sigma == null) {
        drawing = false;
        return;
      }
      const x = xOf(startOffset + i);
      const y = yOf(p.sigma);
      if (!drawing) {
        ctx.moveTo(x, y);
        drawing = true;
      } else {
        ctx.lineTo(x, y);
      }
    });
    ctx.strokeStyle = lineCol;
    ctx.lineWidth = 1.9;
    ctx.stroke();

    // Rolling window mean line (breaks cleanly across null samples)
    ctx.beginPath();
    drawing = false;
    hist.forEach((p, i) => {
      if (p.window_sigma == null) {
        drawing = false;
        return;
      }
      const x = xOf(startOffset + i);
      const y = yOf(p.window_sigma);
      if (!drawing) {
        ctx.moveTo(x, y);
        drawing = true;
      } else {
        ctx.lineTo(x, y);
      }
    });
    ctx.strokeStyle = light ? "rgba(17, 24, 39, 0.55)" : "rgba(243, 244, 246, 0.6)";
    ctx.lineWidth = 1.1;
    ctx.stroke();
    ctx.restore();

    // Bottom axis label
    ctx.fillStyle = light ? "#6b7280" : "#6e7582";
    ctx.textAlign = "right";
    ctx.fillText("Last 120 samples", pad.l + cw, h - 5);
  }

  /* ---------- Benchmark Tab ---------- */
  async function openBenchTab() {
    $("benchOverlay").classList.add("open");
    $("tabBench").classList.add("active");
    $("tabLive").classList.remove("active");

    const res = await fetch("/api/benchmarks");
    const data = await res.json();
    const wrap = $("benchContent");

    if (!data.available || !data.scenarios || data.scenarios.length === 0) {
      wrap.innerHTML = `<div class="bench-empty">
        No saved benchmark report found yet.<br/>
        Run <strong>Phase 6</strong> (<code>python eval/run_benchmarks.py</code>) to generate real measured latency, false-alarm rate, and EKF RMSE metrics + charts here.
      </div>`;
      return;
    }

    const rows = data.scenarios
      .map((r) => {
        const det = r.detect_latency_s != null ? `${r.detect_latency_s.toFixed(2)} s` : "—";
        const rec = r.recover_latency_s != null ? `${r.recover_latency_s.toFixed(2)} s` : "—";
        return `<tr>
          <td><strong>${r.scenario}</strong></td>
          <td>${r.false_alarm_pct.toFixed(1)}%</td>
          <td>${det}</td>
          <td>${rec}</td>
          <td>${r.ekf_rmse_m.toFixed(2)} m</td>
          <td>${r.avg_fps ? r.avg_fps.toFixed(1) : "—"}</td>
        </tr>`;
      })
      .join("");

    const benchMapName = (data.map_name || (state.meta && state.meta.map.name) || "OFFLINE MAP").toUpperCase();
    $("benchSubtitle").textContent = `Saved headless simulations over real Esri satellite mosaics (not real flown UAV footage) — ${data.map_name || "offline map"}`;

    let extraHtml = "";
    if (data.reliability) {
      const ep = data.reliability.episode_metrics || {};
      const fr = data.reliability.frame_metrics || {};
      extraHtml += `<div class="bench-card bench-section">
        <div class="panel-title" style="margin-bottom:8px;">BENIGN DISTURBANCE &amp; ANOMALY RELIABILITY (24 EPISODES, 2 SEEDS)</div>
        <div class="bench-stats-row">
          <span>Episode: <strong>TP=${ep.TP} FP=${ep.FP} TN=${ep.TN} FN=${ep.FN}</strong> (F1 <strong>${Number(ep.f1).toFixed(3)}</strong>)</span>
          <span>Frame: <strong>P=${Number(fr.precision).toFixed(3)} R=${Number(fr.recall).toFixed(3)} F1=${Number(fr.f1).toFixed(3)}</strong></span>
          <span>Benign exposure: <strong>${data.reliability.benign_false_alarm_episodes}</strong> false-alarm episodes in <strong>${Number(data.reliability.benign_exposure_s).toFixed(0)} s</strong></span>
        </div>
        <img class="bench-chart-img" src="${data.reliability.chart_url}" alt="Reliability confusion matrix and benign vs anomaly alarm rate chart" />
      </div>`;
    }

    if (data.geo2 && data.geo2.algorithms) {
      const gRows = Object.entries(data.geo2.algorithms)
        .map(([algo, st]) => `<tr>
          <td><strong>${algo.toUpperCase()}</strong></td>
          <td>${st.lock_rate_pct.toFixed(1)}%</td>
          <td>${st.mean_err_m != null ? `${st.mean_err_m.toFixed(2)} m` : "—"}</td>
          <td>${st.avg_inliers.toFixed(1)}</td>
          <td>${st.false_alarm_pct.toFixed(1)}%</td>
          <td>${st.jump_detect_latency_s != null ? `${st.jump_detect_latency_s.toFixed(2)} s` : "—"}</td>
          <td>${st.avg_latency_ms.toFixed(1)} ms</td>
        </tr>`)
        .join("");
      const tr = data.geo2.terrain_risk || {};
      extraHtml += `<div class="bench-card bench-section">
        <div class="panel-title" style="margin-bottom:8px;">UNSEEN SECOND GEOGRAPHY — ${(data.geo2.map_name || "GEO2").toUpperCase()} (ZERO RETUNING)</div>
        <div class="bench-stats-row">
          <span>Visual observability: <strong>HIGH ${tr.safe_pct}%</strong> • <strong>MOD ${tr.caution_pct}%</strong> • <strong>LOW ${tr.blind_spot_pct}%</strong></span>
        </div>
        <table class="bench-table">
          <thead><tr><th>MATCHER</th><th>LOCK RATE</th><th>MEAN ERR</th><th>INLIERS</th><th>FALSE ALARM</th><th>JUMP DETECT</th><th>LATENCY</th></tr></thead>
          <tbody>${gRows}</tbody>
        </table>
      </div>`;
    }

    if (data.robustness) {
      const rec = data.robustness.sensor_dropout_recovery || {};
      const recText = Object.entries(rec)
        .map(([algo, d]) => `${algo.toUpperCase()}: relock ${d.relock_frames_after_restore} fr, final err ${d.final_err_m} m`)
        .join(" • ");
      extraHtml += `<div class="bench-card bench-section">
        <div class="panel-title" style="margin-bottom:8px;">10-CONDITION ROBUSTNESS SWEEP (ORB VS. SIFT)</div>
        <div class="bench-stats-row">
          <span>12-frame camera blackout recovery: <strong>${recText}</strong></span>
        </div>
        <img class="bench-chart-img" src="${data.robustness.chart_url}" alt="ORB vs SIFT 10-condition robustness charts" />
      </div>`;
    }

    wrap.innerHTML = `<div class="bench-grid">
      <div class="bench-card">
        <div class="panel-title" style="margin-bottom:10px;">BASELINE SCENARIO METRICS (${benchMapName})</div>
        <table class="bench-table">
          <thead><tr><th>SCENARIO</th><th>FALSE ALARM</th><th>DETECT</th><th>RECOVER</th><th>FILTER RMSE</th><th>SIM Hz</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <div class="bench-card">
        <div class="panel-title" style="margin-bottom:10px;">DETECTION LATENCY (LOWER IS FASTER)</div>
        <canvas id="benchChartCanvas"></canvas>
      </div>
    </div>${extraHtml}`;

    state.lastBenchScenarios = data.scenarios;
    drawBenchChart(data.scenarios);
  }

  function drawBenchChart(scenarios) {
    const canvas = $("benchChartCanvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const { w, h } = resizeCanvasHiDPI(canvas, ctx);
    ctx.clearRect(0, 0, w, h);

    const light = isLight();
    const items = scenarios.filter((r) => r.detect_latency_s != null);
    if (items.length === 0) return;
    const maxV = Math.max(8, ...items.map((r) => r.detect_latency_s)) * 1.15;
    const padL = 120;
    const barArea = w - padL - 54;
    const rowH = Math.min(44, (h - 24) / items.length);

    ctx.font = "11px Consolas, monospace";
    items.forEach((r, i) => {
      const y = 16 + i * rowH;
      const bw = (r.detect_latency_s / maxV) * barArea;
      ctx.fillStyle = light ? "#4b5563" : "#a1a7b3";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(r.scenario, padL - 10, y + 12);

      ctx.fillStyle = r.detect_latency_s < 2 ? (light ? "#198754" : "#34b876") : (light ? "#c07612" : "#e09f3e");
      ctx.fillRect(padL, y + 3, Math.max(3, bw), 18);

      ctx.fillStyle = light ? "#111827" : "#f3f4f6";
      ctx.textAlign = "left";
      ctx.fillText(`${r.detect_latency_s.toFixed(2)}s`, padL + bw + 8, y + 12);
    });
  }

  /* ---------- Events ---------- */
  function bindEvents() {
    // Map zoom
    mapCanvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.14 : 0.88;
        state.zoom = Math.max(0.45, Math.min(4.0, state.zoom * factor));
      },
      { passive: false }
    );

    // Helper to test if pointer is near the draggable red GPS marker
    const isNearGpsPin = (clientX, clientY) => {
      if (!state.snap || !state.snap.positions || !state.snap.positions.gps_px) return false;
      const rect = mapCanvas.getBoundingClientRect();
      const [gx, gy] = mapToScreen(
        state.snap.positions.gps_px[0],
        state.snap.positions.gps_px[1],
        rect.width,
        rect.height
      );
      return Math.hypot(clientX - rect.left - gx, clientY - rect.top - gy) <= 22;
    };

    // Map click-to-fly, pan drag, and direct red GPS pin spoofing drag
    mapCanvas.addEventListener("pointerdown", (e) => {
      state.dragging = true;
      state.pointerMoved = false;
      state.dragStartX = e.clientX;
      state.dragStartY = e.clientY;
      state.camStartX = state.camX;
      state.camStartY = state.camY;
      if (isNearGpsPin(e.clientX, e.clientY)) {
        state.dragMode = "gps";
        mapCanvas.style.cursor = "grabbing";
      } else {
        state.dragMode = "pan";
      }
    });

    window.addEventListener("pointermove", (e) => {
      if (!state.dragging) {
        if (e.target === mapCanvas) {
          mapCanvas.style.cursor = isNearGpsPin(e.clientX, e.clientY) ? "grab" : "crosshair";
        }
        return;
      }
      const dx = e.clientX - state.dragStartX;
      const dy = e.clientY - state.dragStartY;
      if (state.dragMode === "gps" && state.meta) {
        state.pointerMoved = true;
        const now = performance.now();
        if (now - state.lastGpsDragMs > 55) {
          state.lastGpsDragMs = now;
          const rect = mapCanvas.getBoundingClientRect();
          const [pxX, pxY] = screenToMap(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
          const cx = Math.max(0, Math.min(state.meta.map.width_px, pxX));
          const cy = Math.max(0, Math.min(state.meta.map.height_px, pxY));
          postJSON("/api/gps-drag", { px_x: cx, px_y: cy });
        }
        return;
      }
      if (Math.hypot(dx, dy) > 5) {
        state.pointerMoved = true;
        state.follow = false;
        $("btnFollow").classList.remove("active");
        state.camX = state.camStartX - dx / state.zoom;
        state.camY = state.camStartY - dy / state.zoom;
      }
    });

    window.addEventListener("pointerup", (e) => {
      if (!state.dragging) return;
      const mode = state.dragMode;
      state.dragging = false;
      state.dragMode = "pan";
      mapCanvas.style.cursor = isNearGpsPin(e.clientX, e.clientY) ? "grab" : "crosshair";
      if (mode === "pan" && !state.pointerMoved && e.target === mapCanvas && state.meta) {
        const rect = mapCanvas.getBoundingClientRect();
        const [pxX, pxY] = screenToMap(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
        if (pxX >= 0 && pxY >= 0 && pxX <= state.meta.map.width_px && pxY <= state.meta.map.height_px) {
          postJSON("/api/waypoint", { px_x: pxX, px_y: pxY });
        }
      }
    });

    // Keyboard WASD / Arrows steering
    const steerKeys = new Set(["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "w", "a", "s", "d", "W", "A", "S", "D"]);
    const syncSteer = () => {
      let vx = 0;
      let vy = 0;
      if (state.keysDown.has("ArrowLeft") || state.keysDown.has("a") || state.keysDown.has("A")) vx -= 22;
      if (state.keysDown.has("ArrowRight") || state.keysDown.has("d") || state.keysDown.has("D")) vx += 22;
      if (state.keysDown.has("ArrowUp") || state.keysDown.has("w") || state.keysDown.has("W")) vy -= 22;
      if (state.keysDown.has("ArrowDown") || state.keysDown.has("s") || state.keysDown.has("S")) vy += 22;
      const key = `${vx},${vy}`;
      if (key !== state.lastSteerSent) {
        state.lastSteerSent = key;
        postJSON("/api/steer", { vx_mps: vx, vy_mps: vy });
      }
    };
    window.addEventListener("keydown", (e) => {
      if (steerKeys.has(e.key)) {
        if (e.key.startsWith("Arrow")) e.preventDefault();
        state.keysDown.add(e.key);
        syncSteer();
      }
    });
    window.addEventListener("keyup", (e) => {
      if (steerKeys.has(e.key)) {
        state.keysDown.delete(e.key);
        syncSteer();
      }
    });

    // Theme toggle (Dark Graphite <-> Light Daylight)
    $("btnTheme").onclick = () => applyTheme(state.theme === "dark" ? "light" : "dark");

    // Map tools
    $("btnRiskMap").onclick = () => {
      state.showRiskMap = !state.showRiskMap;
      $("btnRiskMap").classList.toggle("risk-active", state.showRiskMap);
      $("riskLegend").classList.toggle("visible", state.showRiskMap);
    };
    $("btnFollow").onclick = () => {
      state.follow = !state.follow;
      $("btnFollow").classList.toggle("active", state.follow);
    };
    $("btnZoomIn").onclick = () => (state.zoom = Math.min(4.0, state.zoom * 1.25));
    $("btnZoomOut").onclick = () => (state.zoom = Math.max(0.45, state.zoom * 0.8));
    $("btnFitMap").onclick = fitMap;

    // Tabs & overlays
    const clearTopOverlays = () => {
      $("benchOverlay").classList.remove("open");
      $("howOverlay").classList.remove("open");
      $("tabLive").classList.remove("active");
      $("tabBench").classList.remove("active");
      $("tabHow").classList.remove("active");
    };
    $("tabLive").onclick = () => {
      clearTopOverlays();
      $("tabLive").classList.add("active");
    };
    $("tabHow").onclick = () => {
      clearTopOverlays();
      $("howOverlay").classList.add("open");
      $("tabHow").classList.add("active");
    };
    $("btnCloseHow").onclick = () => $("tabLive").click();
    $("tabBench").onclick = () => {
      clearTopOverlays();
      openBenchTab();
    };
    $("btnCloseBench").onclick = () => $("tabLive").click();
    $("tabMav").onclick = () => {
      const open = $("mavDrawer").classList.toggle("open");
      $("tabMav").classList.toggle("active", open);
    };
    $("btnCloseMav").onclick = () => {
      $("mavDrawer").classList.remove("open");
      $("tabMav").classList.remove("active");
    };

    // Guided Demo Mode
    const setDemoOpen = (open) => {
      state.demoOpen = open;
      $("demoCard").classList.toggle("open", open);
      $("tabDemo").classList.toggle("active", open);
      if (open) {
        clearTopOverlays();
        $("tabLive").classList.add("active");
        renderDemoCard();
      }
    };
    $("tabDemo").onclick = () => setDemoOpen(!state.demoOpen);
    $("btnExitDemo").onclick = () => setDemoOpen(false);
    $("btnDemoPrev").onclick = () => {
      if (state.demoStep > 0) {
        state.demoStep -= 1;
        renderDemoCard();
      }
    };
    $("btnDemoPause").onclick = () => {
      postJSON("/api/control", { action: "toggle_pause" });
      showFeedback(state.snap && state.snap.paused ? "Demo simulation resumed." : "Demo simulation paused.");
    };
    $("btnDemoNext").onclick = () => {
      if (state.demoStep < DEMO_STEPS.length - 1) {
        state.demoStep += 1;
        renderDemoCard();
      }
    };
    $("btnDemoRestart").onclick = () => {
      state.demoStep = 0;
      postJSON("/api/control", { action: "reset" });
      showFeedback("Demo restarted — simulation reset.");
      renderDemoCard();
    };

    // Matcher & Blur test
    $("btnAlgoOrb").onclick = () => {
      postJSON("/api/control", { matcher: "orb" });
      showFeedback("Switched visual feature matcher to ORB (fast binary).");
    };
    $("btnAlgoSift").onclick = () => {
      postJSON("/api/control", { matcher: "sift" });
      showFeedback("Switched visual feature matcher to SIFT (scale/rotation invariant).");
    };
    $("btnBlurTest").onclick = () => {
      const next = !(state.snap && state.snap.blur_test);
      postJSON("/api/control", { blur_test: next });
      showFeedback(next ? "Simulated camera blur enabled — observing optical-flow fallback." : "Simulated camera blur disabled.");
    };

    // Attack injector bar
    document.querySelectorAll("[data-attack]").forEach((btn) => {
      btn.onclick = () => {
        const mode = btn.dataset.attack;
        postJSON("/api/attack", { mode });
        showFeedback(ATTACK_FEEDBACK[mode] || `Simulated ${mode} triggered.`);
      };
    });
    $("btnClearAttack").onclick = () => {
      postJSON("/api/attack", { mode: "NONE" });
      showFeedback(ATTACK_FEEDBACK.NONE);
    };

    // Flight deck
    $("btnPatrol").onclick = () => {
      postJSON("/api/control", { action: "patrol" });
      showFeedback("Resumed automatic waypoint patrol.");
    };
    $("btnPause").onclick = () => postJSON("/api/control", { action: "toggle_pause" });
    $("btnSpeed").onclick = () => {
      const cur = state.snap ? state.snap.speed_mult : 1;
      const next = cur >= 2 ? 1 : 2;
      postJSON("/api/control", { speed_mult: next });
    };
    $("btnReset").onclick = () => {
      postJSON("/api/control", { action: "reset" });
      state.follow = true;
      $("btnFollow").classList.add("active");
      showFeedback("Drone, filter, trails, and detector reset.");
    };
  }

  init();
})();
