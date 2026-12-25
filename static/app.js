/* Practical 3 · PuLP Production Planning Studio + Google Gemini API */

const LINE_COLORS = [
  "#2563eb", // blue
  "#d97706", // amber
  "#9333ea", // purple
  "#db2777", // pink
  "#0891b2", // cyan
  "#65a30d", // lime
];

const state = {
  presets: [],
  activePresetId: "classic_furniture",
  problem: {
    problem_name: "Production_Planning_Profit_Maximization",
    currency: "$",
    variable_type: "Continuous",
    products: [],
    constraints: [],
  },
  solution: null,
  apiKey: sessionStorage.getItem("gemini_api_key") || "",
  envKeyConfigured: false,
  keyVerified: false,
  model: "gemini-3.8-flash",
  chatHistory: [],
  agentData: { profit_a: 40, profit_b: 30, machine: 100, labor: 80 },
  backendAvailable: true,
  solveTimer: null,
};

// --- DOM refs ---
const el = (id) => document.getElementById(id);

const fmtNum = (val, decimals = 2) => {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  const n = Number(val);
  if (Math.abs(n) < 1e-9) return "0";
  if (Number.isInteger(n)) return n.toLocaleString();
  return n.toLocaleString(undefined, { maximumFractionDigits: decimals });
};

const fmtMoney = (val, cur = state.problem.currency || "$") => {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return `${cur}${Number(val).toLocaleString(undefined, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
};

const deepClone = (obj) => JSON.parse(JSON.stringify(obj));

function setBanner(msg, type = "ok") {
  const banner = el("apiBanner");
  if (!msg) {
    banner.classList.add("hidden");
    banner.textContent = "";
    return;
  }
  banner.textContent = msg;
  banner.className = `api-banner ${type}`;
}

function updateApiStatusUI() {
  const pill = el("apiStatusPill");
  const text = el("apiStatusText");
  const clearBtn = el("clearKeyBtn");
  const callout = el("aiKeyCallout");

  pill.classList.remove("connected", "error");
  if (state.apiKey) {
    clearBtn.classList.remove("hidden");
    if (state.keyVerified) {
      pill.classList.add("connected");
      text.textContent = `Gemini Connected (${state.model})`;
      callout.classList.add("hidden");
    } else {
      text.textContent = "Key Entered (Unverified)";
      callout.classList.add("hidden");
    }
  } else if (state.envKeyConfigured) {
    clearBtn.classList.add("hidden");
    pill.classList.add("connected");
    text.textContent = "Server .env Key Ready";
    callout.classList.add("hidden");
  } else {
    clearBtn.classList.add("hidden");
    text.textContent = "API Key Not Set";
    callout.classList.remove("hidden");
  }
}

async function init() {
  // Restore session key in input (masked)
  if (state.apiKey) {
    el("apiKeyInput").value = state.apiKey;
  }

  bindEvents();

  try {
    const healthResp = await fetch("/api/health");
    if (!healthResp.ok) throw new Error("Static mode");
    const healthRes = await healthResp.json();
    const presetRes = await fetch("/api/presets").then((r) => r.json());

    state.backendAvailable = true;
    state.envKeyConfigured = Boolean(healthRes.env_api_key_configured);
    if (healthRes.default_model) {
      state.model = healthRes.default_model;
      const sel = el("modelSelect");
      if (![...sel.options].some((o) => o.value === state.model)) {
        const opt = document.createElement("option");
        opt.value = state.model;
        opt.textContent = state.model;
        sel.prepend(opt);
      }
      sel.value = state.model;
    }

    state.presets = presetRes.presets || [];
    renderPresetPills();
    updateApiStatusUI();

    const defaultId = presetRes.default_preset || (state.presets[0] && state.presets[0].id);
    if (defaultId) {
      loadPreset(defaultId);
    }
  } catch (_err) {
    // Hosted on static GitHub Pages — seamlessly switch to built-in JS Simplex + direct Gemini API!
    state.backendAvailable = false;
    state.envKeyConfigured = false;
    state.presets = window.LocalLP ? window.LocalLP.PRESETS : [];
    renderPresetPills();
    updateApiStatusUI();
    if (state.presets.length > 0) {
      loadPreset(state.presets[0].id);
    }
  }
}

function bindEvents() {
  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      el(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "graph" && state.solution && state.solution.geometry_2d) {
        drawFeasibleRegion(state.solution.geometry_2d, state.problem.currency);
      }
    });
  });

  // API key controls
  el("toggleKeyBtn").addEventListener("click", () => {
    const inp = el("apiKeyInput");
    inp.type = inp.type === "password" ? "text" : "password";
  });

  el("modelSelect").addEventListener("change", (e) => {
    state.model = e.target.value;
    updateApiStatusUI();
  });

  el("connectKeyBtn").addEventListener("click", verifyAndConnectApiKey);

  el("clearKeyBtn").addEventListener("click", () => {
    state.apiKey = "";
    state.keyVerified = false;
    sessionStorage.removeItem("gemini_api_key");
    el("apiKeyInput").value = "";
    setBanner("API key cleared from this browser session.", "ok");
    updateApiStatusUI();
  });

  // Controls
  el("currencySelect").addEventListener("change", (e) => {
    state.problem.currency = e.target.value;
    scheduleSolve(50);
  });
  el("varTypeSelect").addEventListener("change", (e) => {
    state.problem.variable_type = e.target.value;
    scheduleSolve(50);
  });
  el("solveBtn").addEventListener("click", () => solveNow());
  el("resetPresetBtn").addEventListener("click", () => loadPreset(state.activePresetId));

  // Add product / constraint
  el("addProductBtn").addEventListener("click", () => {
    if (state.problem.products.length >= 12) return;
    const idx = state.problem.products.length + 1;
    state.problem.products.push({
      name: `Product ${idx}`,
      symbol: `x${idx}`,
      profit: 20,
      min_qty: 0,
      max_qty: null,
    });
    state.problem.constraints.forEach((c) => c.coefficients.push(1));
    renderProblemTables();
    renderSliders();
    scheduleSolve(80);
  });

  el("addConstraintBtn").addEventListener("click", () => {
    if (state.problem.constraints.length >= 20) return;
    const idx = state.problem.constraints.length + 1;
    state.problem.constraints.push({
      name: `Constraint ${idx}`,
      coefficients: state.problem.products.map(() => 1),
      sense: "<=",
      rhs: 100,
      unit: "hrs",
    });
    renderProblemTables();
    renderSliders();
    scheduleSolve(80);
  });

  // ProductionAgent CLI loop
  el("agentCmdForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const cmd = el("agentCmdInput").value.trim();
    if (!cmd) return;
    el("agentCmdInput").value = "";
    runAgentCommand(cmd);
  });
  document.querySelectorAll(".agent-chip").forEach((chip) => {
    chip.addEventListener("click", () => runAgentCommand(chip.dataset.cmd));
  });
  el("agentResetBtn").addEventListener("click", () => {
    state.agentData = { profit_a: 40, profit_b: 30, machine: 100, labor: 80 };
    el("agentTerminal").textContent =
      "Production Planning Agent. Type 'solve', 'set machine 120' or 'exit'.";
    loadPreset("classic_furniture");
  });

  // Natural language formulator
  el("nlExampleBtn").addEventListener("click", () => {
    el("nlPromptInput").value =
      "A workshop makes Steel Frames ($75 profit) and Aluminum Frames ($55 profit). " +
      "Each Steel Frame needs 4 machine hours and 2 labor hours. Each Aluminum Frame needs " +
      "2 machine hours and 3 labor hours. Weekly capacity is 160 machine hours and 140 labor hours, " +
      "with at most 35 Steel Frames demanded. Maximize weekly profit.";
  });
  el("nlSolveBtn").addEventListener("click", formulateWithGoogleApi);

  // Copy & download
  el("copyConsoleBtn").addEventListener("click", () => {
    if (state.solution) copyText(state.solution.console_output, el("copyConsoleBtn"), "Copied!");
  });
  el("copyCodeBtn").addEventListener("click", () => {
    if (state.solution) copyText(state.solution.python_code, el("copyCodeBtn"), "Copied!");
  });
  el("downloadCodeBtn").addEventListener("click", () => {
    if (!state.solution) return;
    const blob = new Blob([state.solution.python_code], { type: "text/x-python" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "practical3_production_lp.py";
    a.click();
    URL.revokeObjectURL(url);
  });

  // AI Assistant
  el("analyzeNowBtn").addEventListener("click", analyzeCurrentWithGemini);
  document.querySelectorAll(".chip-btn").forEach((chip) => {
    chip.addEventListener("click", () => {
      el("chatInput").value = chip.dataset.prompt;
      sendChatMessage(chip.dataset.prompt);
    });
  });
  el("chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const msg = el("chatInput").value.trim();
    if (!msg) return;
    el("chatInput").value = "";
    sendChatMessage(msg);
  });

  // Resize canvas crisply
  window.addEventListener("resize", () => {
    if (state.solution && state.solution.geometry_2d) {
      drawFeasibleRegion(state.solution.geometry_2d, state.problem.currency);
    }
  });
}

function copyText(text, btn, label) {
  navigator.clipboard.writeText(text).then(() => {
    const orig = btn.textContent;
    btn.textContent = label;
    setTimeout(() => (btn.textContent = orig), 1400);
  });
}

function renderPresetPills() {
  const wrap = el("presetPills");
  wrap.innerHTML = "";
  state.presets.forEach((p) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `preset-pill ${p.id === state.activePresetId ? "active" : ""}`;
    btn.textContent = p.name;
    btn.title = p.description;
    btn.addEventListener("click", () => loadPreset(p.id));
    wrap.appendChild(btn);
  });
}

function loadPreset(presetId) {
  const preset = state.presets.find((p) => p.id === presetId);
  if (!preset) return;
  state.activePresetId = preset.id;
  state.problem = {
    problem_name: preset.problem_name,
    currency: preset.currency || "$",
    variable_type: preset.variable_type || "Continuous",
    products: deepClone(preset.products),
    constraints: deepClone(preset.constraints),
  };
  el("currencySelect").value = state.problem.currency;
  el("varTypeSelect").value = state.problem.variable_type;
  renderPresetPills();
  renderProblemTables();
  renderSliders();
  solveNow();
}

function renderProblemTables() {
  // Products table
  const pBody = el("productsTbody");
  pBody.innerHTML = "";
  state.problem.products.forEach((p, i) => {
    p.symbol = `x${i + 1}`;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><span class="sym-pill">${p.symbol}</span></td>
      <td><input type="text" value="${escapeAttr(p.name)}" data-pi="${i}" data-pk="name" /></td>
      <td><input type="number" step="any" value="${p.profit}" data-pi="${i}" data-pk="profit" /></td>
      <td><input type="number" step="any" min="0" value="${p.min_qty ?? 0}" data-pi="${i}" data-pk="min_qty" /></td>
      <td><input type="number" step="any" min="0" placeholder="∞" value="${p.max_qty ?? ""}" data-pi="${i}" data-pk="max_qty" /></td>
      <td><button type="button" class="row-del-btn" data-del-prod="${i}" title="Remove product" ${state.problem.products.length <= 1 ? "disabled" : ""}>×</button></td>
    `;
    pBody.appendChild(tr);
  });

  pBody.querySelectorAll("input").forEach((inp) => {
    inp.addEventListener("input", () => {
      const idx = Number(inp.dataset.pi);
      const key = inp.dataset.pk;
      if (key === "name") {
        state.problem.products[idx].name = inp.value;
        renderConstraintsHead();
      } else if (key === "max_qty") {
        state.problem.products[idx].max_qty = inp.value === "" ? null : Number(inp.value);
      } else {
        state.problem.products[idx][key] = Number(inp.value || 0);
      }
      scheduleSolve(200);
    });
  });

  pBody.querySelectorAll("[data-del-prod]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.delProd);
      if (state.problem.products.length <= 1) return;
      state.problem.products.splice(idx, 1);
      state.problem.constraints.forEach((c) => c.coefficients.splice(idx, 1));
      renderProblemTables();
      renderSliders();
      scheduleSolve(80);
    });
  });

  renderConstraintsHead();
  renderConstraintsBody();
}

function renderConstraintsHead() {
  const thead = el("constraintsThead");
  const prodCols = state.problem.products
    .map((p, i) => `<th>${escapeHtml(p.symbol || `x${i + 1}`)}<br><small style="font-weight:500;text-transform:none">${escapeHtml(p.name.slice(0, 12))}</small></th>`)
    .join("");
  thead.innerHTML = `
    <tr>
      <th>Constraint</th>
      ${prodCols}
      <th>Sign</th>
      <th>RHS Limit</th>
      <th>Unit</th>
      <th></th>
    </tr>
  `;
}

function renderConstraintsBody() {
  const cBody = el("constraintsTbody");
  cBody.innerHTML = "";
  state.problem.constraints.forEach((c, j) => {
    const tr = document.createElement("tr");
    const coeffCells = state.problem.products
      .map(
        (_, i) =>
          `<td><input type="number" step="any" value="${c.coefficients[i] ?? 0}" data-cj="${j}" data-ci="${i}" /></td>`
      )
      .join("");
    tr.innerHTML = `
      <td><input type="text" value="${escapeAttr(c.name)}" data-cj="${j}" data-ck="name" style="min-width:115px" /></td>
      ${coeffCells}
      <td>
        <select data-cj="${j}" data-ck="sense" style="min-width:58px">
          <option value="<=" ${c.sense === "<=" ? "selected" : ""}>≤</option>
          <option value=">=" ${c.sense === ">=" ? "selected" : ""}>≥</option>
          <option value="=" ${c.sense === "=" ? "selected" : ""}>=</option>
        </select>
      </td>
      <td><input type="number" step="any" value="${c.rhs}" data-cj="${j}" data-ck="rhs" /></td>
      <td><input type="text" value="${escapeAttr(c.unit || "")}" data-cj="${j}" data-ck="unit" style="min-width:48px" /></td>
      <td><button type="button" class="row-del-btn" data-del-cons="${j}" title="Remove constraint" ${state.problem.constraints.length <= 1 ? "disabled" : ""}>×</button></td>
    `;
    cBody.appendChild(tr);
  });

  cBody.querySelectorAll("input, select").forEach((inp) => {
    inp.addEventListener("input", () => {
      const j = Number(inp.dataset.cj);
      if (inp.dataset.ci !== undefined) {
        state.problem.constraints[j].coefficients[Number(inp.dataset.ci)] = Number(inp.value || 0);
      } else {
        const key = inp.dataset.ck;
        state.problem.constraints[j][key] = key === "rhs" ? Number(inp.value || 0) : inp.value;
        if (key === "rhs" || key === "name" || key === "unit") {
          renderSliders();
        }
      }
      scheduleSolve(200);
    });
  });

  cBody.querySelectorAll("[data-del-cons]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const j = Number(btn.dataset.delCons);
      if (state.problem.constraints.length <= 1) return;
      state.problem.constraints.splice(j, 1);
      renderProblemTables();
      renderSliders();
      scheduleSolve(80);
    });
  });
}

function renderSliders() {
  const wrap = el("slidersContainer");
  wrap.innerHTML = "";
  state.problem.constraints.forEach((c, j) => {
    const base = Math.max(Math.abs(Number(c.rhs) || 0), 20);
    const maxVal = Math.ceil((base * 2.0) / 10) * 10;
    const row = document.createElement("div");
    row.className = "slider-row";
    row.innerHTML = `
      <div class="slider-top">
        <span>${escapeHtml(c.name)}</span>
        <span class="slider-val" id="sliderVal-${j}">${fmtNum(c.rhs)} ${escapeHtml(c.unit || "")}</span>
      </div>
      <input type="range" min="0" max="${maxVal}" step="${maxVal > 300 ? 5 : 1}" value="${c.rhs}" data-sj="${j}" />
    `;
    wrap.appendChild(row);
  });

  wrap.querySelectorAll('input[type="range"]').forEach((rng) => {
    rng.addEventListener("input", () => {
      const j = Number(rng.dataset.sj);
      const val = Number(rng.value);
      state.problem.constraints[j].rhs = val;
      el(`sliderVal-${j}`).textContent = `${fmtNum(val)} ${state.problem.constraints[j].unit || ""}`;
      // Keep table RHS input synced
      const tblInput = el("constraintsTbody").querySelector(`input[data-cj="${j}"][data-ck="rhs"]`);
      if (tblInput) tblInput.value = val;
      scheduleSolve(90);
    });
  });
}

function scheduleSolve(delayMs = 150) {
  clearTimeout(state.solveTimer);
  state.solveTimer = setTimeout(solveNow, delayMs);
}

function showSolverError(msg) {
  const box = el("solverError");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = msg;
  box.classList.remove("hidden");
}

async function solveNow() {
  showSolverError("");
  if (!state.backendAvailable && window.LocalLP) {
    const data = window.LocalLP.solveProductionLP(state.problem);
    if (data.status !== "success") {
      showSolverError(data.detail || "Unable to solve problem.");
      return;
    }
    state.solution = data;
    renderSolution(data);
    return;
  }
  try {
    const res = await fetch("/api/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.problem),
    });
    const data = await res.json();
    if (!res.ok) {
      showSolverError(data.detail || "Unable to solve problem.");
      return;
    }
    state.solution = data;
    renderSolution(data);
  } catch (_err) {
    if (window.LocalLP) {
      state.backendAvailable = false;
      const data = window.LocalLP.solveProductionLP(state.problem);
      if (data.status === "success") {
        state.solution = data;
        renderSolution(data);
        return;
      }
    }
    showSolverError("Unable to solve problem.");
  }
}

function renderSolution(sol) {
  const cur = sol.currency || "$";

  // KPI cards
  const statusEl = el("kpiStatus");
  statusEl.textContent = sol.solver_status;
  statusEl.className = `status-badge ${sol.is_optimal ? "optimal" : "bad"}`;
  el("kpiSolverMeta").textContent = `PuLP v${sol.pulp_version} · ${sol.variable_type}`;
  el("kpiFormula").textContent = sol.objective_formula;

  el("kpiProfit").textContent = sol.is_optimal ? fmtMoney(sol.objective_value, cur) : "No Optimum";
  el("kpiProfitSub").textContent = sol.is_optimal
    ? `Maximized across ${sol.decision_variables.length} decision variables`
    : `Solver reported: ${sol.solver_status}`;

  const kpiVars = el("kpiVars");
  kpiVars.innerHTML = sol.decision_variables
    .map(
      (v) =>
        `<div class="var-chip">${escapeHtml(v.name)}: <span>${
          v.optimal_value !== null ? fmtNum(v.optimal_value, 2) : "—"
        }</span></div>`
    )
    .join("");

  const bindingList = sol.constraints.filter((c) => c.is_binding);
  el("kpiBindingCount").textContent = `${bindingList.length} / ${sol.constraints.length}`;
  const withShadow = bindingList
    .filter((c) => c.shadow_price !== null && c.shadow_price > 0)
    .sort((a, b) => b.shadow_price - a.shadow_price);
  if (withShadow.length > 0) {
    const top = withShadow[0];
    el("kpiBottleneck").textContent = `Expand ${top.name}: +${fmtMoney(top.shadow_price, cur)}/unit`;
  } else if (bindingList.length > 0) {
    el("kpiBottleneck").textContent = `Binding: ${bindingList.map((b) => b.name).join(", ")}`;
  } else {
    el("kpiBottleneck").textContent = sol.is_optimal ? "All constraints have spare slack" : "—";
  }

  // Console & code
  el("consoleOutput").textContent = sol.console_output;
  el("pythonCodeOutput").textContent = sol.python_code;

  // Graph or Multi-bar breakdown
  if (sol.geometry_2d) {
    el("graph2dWrapper").classList.remove("hidden");
    el("graphMultiWrapper").classList.add("hidden");
    renderLegendAndCorners(sol.geometry_2d, cur);
    drawFeasibleRegion(sol.geometry_2d, cur);
  } else {
    el("graph2dWrapper").classList.add("hidden");
    el("graphMultiWrapper").classList.remove("hidden");
    renderMultiBars(sol, cur);
  }

  // Utilization & variable summary
  renderUtilization(sol, cur);
}

function renderLegendAndCorners(geo, cur) {
  const legend = el("graphLegend");
  legend.innerHTML = geo.lines
    .map(
      (ln, idx) =>
        `<span class="legend-item"><span class="legend-swatch" style="background:${
          LINE_COLORS[idx % LINE_COLORS.length]
        }"></span>${escapeHtml(ln.name)}</span>`
    )
    .join("") +
    `<span class="legend-item"><span class="legend-swatch" style="background:#0f766e;height:3px;"></span>Iso-Profit</span>`;

  el("cornerColX").textContent = geo.x_label;
  el("cornerColY").textContent = geo.y_label;
  const tbody = el("cornersTbody");
  if (!geo.corners.length) {
    tbody.innerHTML = `<tr><td colspan="5" style="color:var(--text-light)">No feasible corner points exist for these constraints.</td></tr>`;
    return;
  }
  tbody.innerHTML = geo.corners
    .map(
      (pt, i) => `
      <tr class="${pt.is_optimal ? "optimal-row" : ""}">
        <td>${String.fromCharCode(65 + i)} (${fmtNum(pt.x)}, ${fmtNum(pt.y)})</td>
        <td class="mono">${fmtNum(pt.x)}</td>
        <td class="mono">${fmtNum(pt.y)}</td>
        <td class="mono">${fmtMoney(pt.profit, cur)}</td>
        <td>${pt.is_optimal ? '<span class="tag-pill tag-optimal">OPTIMAL ★</span>' : "Feasible"}</td>
      </tr>
    `
    )
    .join("");
}

function drawFeasibleRegion(geo, cur) {
  const canvas = el("lpCanvas");
  const parentWidth = canvas.parentElement.clientWidth - 16;
  const width = Math.max(360, parentWidth || 720);
  const height = Math.round(Math.min(460, Math.max(320, width * 0.6)));
  const dpr = window.devicePixelRatio || 1;

  canvas.width = width * dpr;
  canvas.height = height * dpr;
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;

  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  const pad = { top: 28, right: 28, bottom: 52, left: 62 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxX = Math.max(geo.max_x, 1);
  const maxY = Math.max(geo.max_y, 1);
  const toX = (x) => pad.left + (x / maxX) * plotW;
  const toY = (y) => pad.top + plotH - (y / maxY) * plotH;

  // Grid
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.font = "11px Inter, sans-serif";
  ctx.fillStyle = "#64748b";
  const ticks = 5;
  for (let i = 0; i <= ticks; i++) {
    const xv = (maxX / ticks) * i;
    const gx = toX(xv);
    ctx.beginPath();
    ctx.moveTo(gx, pad.top);
    ctx.lineTo(gx, pad.top + plotH);
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillText(fmtNum(xv, 1), gx, pad.top + plotH + 18);

    const yv = (maxY / ticks) * i;
    const gy = toY(yv);
    ctx.beginPath();
    ctx.moveTo(pad.left, gy);
    ctx.lineTo(pad.left + plotW, gy);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(fmtNum(yv, 1), pad.left - 8, gy + 4);
  }

  // Feasible polygon shading (clipped to plot area)
  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.left, pad.top, plotW, plotH);
  ctx.clip();

  if (geo.polygon && geo.polygon.length >= 3) {
    ctx.beginPath();
    ctx.moveTo(toX(geo.polygon[0].x), toY(geo.polygon[0].y));
    for (let i = 1; i < geo.polygon.length; i++) {
      ctx.lineTo(toX(geo.polygon[i].x), toY(geo.polygon[i].y));
    }
    ctx.closePath();
    ctx.fillStyle = "rgba(15, 118, 110, 0.16)";
    ctx.fill();
    ctx.strokeStyle = "rgba(15, 118, 110, 0.45)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  // Constraint lines
  geo.lines.forEach((ln, idx) => {
    const color = LINE_COLORS[idx % LINE_COLORS.length];
    ctx.strokeStyle = color;
    ctx.lineWidth = ln.is_bound ? 1.8 : 2.2;
    ctx.setLineDash(ln.is_bound ? [6, 5] : []);
    ctx.beginPath();
    if (Math.abs(ln.b) > 1e-9) {
      const y0 = ln.rhs / ln.b;
      const y1 = (ln.rhs - ln.a * maxX) / ln.b;
      ctx.moveTo(toX(0), toY(y0));
      ctx.lineTo(toX(maxX), toY(y1));
    } else if (Math.abs(ln.a) > 1e-9) {
      const xv = ln.rhs / ln.a;
      ctx.moveTo(toX(xv), toY(0));
      ctx.lineTo(toX(xv), toY(maxY));
    }
    ctx.stroke();
  });
  ctx.setLineDash([]);

  // Iso-profit line through optimal point
  if (geo.optimal && (Math.abs(geo.x_profit) > 1e-9 || Math.abs(geo.y_profit) > 1e-9)) {
    const zOpt = geo.x_profit * geo.optimal.x + geo.y_profit * geo.optimal.y;
    ctx.strokeStyle = "#0f766e";
    ctx.lineWidth = 2.2;
    ctx.setLineDash([8, 6]);
    ctx.beginPath();
    if (Math.abs(geo.y_profit) > 1e-9) {
      const y0 = zOpt / geo.y_profit;
      const y1 = (zOpt - geo.x_profit * maxX) / geo.y_profit;
      ctx.moveTo(toX(0), toY(y0));
      ctx.lineTo(toX(maxX), toY(y1));
    } else {
      const xv = zOpt / geo.x_profit;
      ctx.moveTo(toX(xv), toY(0));
      ctx.lineTo(toX(xv), toY(maxY));
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.restore();

  // Axes
  ctx.strokeStyle = "#334155";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, pad.top + plotH);
  ctx.lineTo(pad.left + plotW, pad.top + plotH);
  ctx.stroke();

  // Axis labels
  ctx.fillStyle = "#0f172a";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(`${geo.x_label} (x1 units)`, pad.left + plotW / 2, height - 12);

  ctx.save();
  ctx.translate(18, pad.top + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(`${geo.y_label} (x2 units)`, 0, 0);
  ctx.restore();

  // Corner dots
  geo.corners.forEach((pt) => {
    const px = toX(pt.x);
    const py = toY(pt.y);
    if (pt.is_optimal) return;
    ctx.beginPath();
    ctx.arc(px, py, 5, 0, Math.PI * 2);
    ctx.fillStyle = "#fff";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#334155";
    ctx.stroke();
  });

  // Optimal marker & callout badge
  if (geo.optimal) {
    const ox = toX(geo.optimal.x);
    const oy = toY(geo.optimal.y);
    const zOpt = geo.x_profit * geo.optimal.x + geo.y_profit * geo.optimal.y;

    ctx.beginPath();
    ctx.arc(ox, oy, 12, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(15, 118, 110, 0.22)";
    ctx.fill();

    ctx.beginPath();
    ctx.arc(ox, oy, 6.5, 0, Math.PI * 2);
    ctx.fillStyle = "#0f766e";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#fff";
    ctx.stroke();

    const label = `Optimal (${fmtNum(geo.optimal.x)}, ${fmtNum(geo.optimal.y)}) · Z=${fmtMoney(zOpt, cur)}`;
    ctx.font = "700 11.5px Inter, sans-serif";
    const tw = ctx.measureText(label).width + 14;
    let bx = ox + 12;
    if (bx + tw > width - 10) bx = ox - tw - 12;
    let by = oy - 28;
    if (by < 8) by = oy + 12;

    ctx.fillStyle = "#0f172a";
    roundRect(ctx, bx, by, tw, 22, 6);
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.textAlign = "left";
    ctx.fillText(label, bx + 7, by + 15);
  }
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function renderMultiBars(sol, cur) {
  const wrap = el("multiBarsContainer");
  wrap.innerHTML = sol.decision_variables
    .map(
      (v) => `
      <div class="bar-card">
        <div class="bar-top">
          <span>${escapeHtml(v.name)} <span class="mono" style="color:var(--primary)">(${fmtNum(v.optimal_value, 2)} units)</span></span>
          <span class="mono">${fmtMoney(v.profit_contribution, cur)} · ${v.profit_share_pct}%</span>
        </div>
        <div class="progress-track">
          <div class="progress-fill" style="width:${Math.max(0, Math.min(100, v.profit_share_pct))}%"></div>
        </div>
      </div>
    `
    )
    .join("");
}

function renderUtilization(sol, cur) {
  const wrap = el("utilizationList");
  wrap.innerHTML = sol.constraints
    .map((c) => {
      const pct = c.utilization_pct !== null ? Math.min(100, Math.max(0, c.utilization_pct)) : 0;
      const badge = c.is_binding
        ? '<span class="tag-pill tag-binding">BINDING (Bottleneck)</span>'
        : '<span class="tag-pill tag-slack">NON-BINDING (Slack)</span>';
      const senseSym = c.sense === "<=" ? "≤" : c.sense === ">=" ? "≥" : "=";
      const spText =
        c.shadow_price !== null
          ? `Shadow Price: <strong>${fmtMoney(c.shadow_price, cur)} / ${escapeHtml(c.unit || "unit")}</strong>`
          : `Dual / Shadow Price: <em>${sol.variable_type === "Integer" ? "N/A (ILP)" : "—"}</em>`;
      return `
        <div class="bar-card">
          <div class="bar-top">
            <span>${escapeHtml(c.name)} (${senseSym} ${fmtNum(c.rhs)} ${escapeHtml(c.unit || "")})</span>
            ${badge}
          </div>
          <div class="progress-track">
            <div class="progress-fill ${c.is_binding ? "binding" : ""}" style="width:${pct}%"></div>
          </div>
          <div class="util-meta">
            <span>Used: <strong>${fmtNum(c.used)} ${escapeHtml(c.unit || "")}</strong> (${fmtNum(c.utilization_pct)}%)</span>
            <span>Slack / Surplus: <strong>${fmtNum(c.slack)} ${escapeHtml(c.unit || "")}</strong></span>
            <span>${spText}</span>
          </div>
        </div>
      `;
    })
    .join("");

  el("varsSummaryTbody").innerHTML = sol.decision_variables
    .map(
      (v) => `
      <tr>
        <td><strong>${escapeHtml(v.name)}</strong> <span class="sym-pill">${escapeHtml(v.symbol)}</span></td>
        <td class="mono">${fmtNum(v.optimal_value, 4)}</td>
        <td class="mono">${fmtMoney(v.profit_per_unit, cur)}</td>
        <td class="mono">${fmtMoney(v.profit_contribution, cur)}</td>
        <td class="mono">${v.profit_share_pct}%</td>
        <td class="mono">${v.reduced_cost !== null ? fmtNum(v.reduced_cost, 4) : "—"}</td>
      </tr>
    `
    )
    .join("");
}

// --- ProductionAgent Perceive->Decide->Act command runner ---

async function runAgentCommand(command) {
  const term = el("agentTerminal");
  if (command.toLowerCase() === "exit") {
    state.agentData = { profit_a: 40, profit_b: 30, machine: 100, labor: 80 };
    term.textContent = "Agent exited & reset to defaults. Type 'solve' or 'set machine 120'.";
    loadPreset("classic_furniture");
    return;
  }

  try {
    let data;
    if (!state.backendAvailable && window.LocalLP) {
      data = window.LocalLP.runProductionAgentCommand(command, state.agentData);
    } else {
      const res = await fetch("/api/agent/command", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ command, data: state.agentData }),
      });
      data = await res.json();
      if (!res.ok) {
        term.textContent += `\n\n> ${command}\nError: ${data.detail || "Command failed"}`;
        term.scrollTop = term.scrollHeight;
        return;
      }
    }
    state.agentData = data.data;
    term.textContent += `\n\n> ${command}\n${data.output}`;
    term.scrollTop = term.scrollHeight;

    // Sync the interactive LP studio & 2D feasible region graph with the agent's data!
    state.activePresetId = "classic_furniture";
    state.problem = {
      problem_name: "Production",
      currency: el("currencySelect").value || "$",
      variable_type: "Continuous",
      products: [
        { name: "A", symbol: "A", profit: data.data.profit_a, min_qty: 0, max_qty: null },
        { name: "B", symbol: "B", profit: data.data.profit_b, min_qty: 0, max_qty: null },
      ],
      constraints: [
        { name: "Machine", coefficients: [2, 1], sense: "<=", rhs: data.data.machine, unit: "hrs" },
        { name: "Labor", coefficients: [1, 2], sense: "<=", rhs: data.data.labor, unit: "hrs" },
      ],
    };
    el("varTypeSelect").value = "Continuous";
    renderPresetPills();
    renderProblemTables();
    renderSliders();
    solveNow();
  } catch (err) {
    term.textContent += `\n\n> ${command}\nNetwork error: ${err.message}`;
    term.scrollTop = term.scrollHeight;
  }
}

// --- Google Gemini API actions ---

function getEffectiveApiKey() {
  const inputKey = el("apiKeyInput").value.trim();
  if (inputKey) {
    state.apiKey = inputKey;
    sessionStorage.setItem("gemini_api_key", inputKey);
  }
  return state.apiKey;
}

async function verifyAndConnectApiKey() {
  const key = el("apiKeyInput").value.trim();
  if (!key) {
    setBanner("Please paste your Google Gemini API key first.", "err");
    el("apiKeyInput").focus();
    return;
  }
  const btn = el("connectKeyBtn");
  btn.disabled = true;
  btn.textContent = "Verifying...";
  setBanner("");

  try {
    if (!state.backendAvailable && window.LocalLP) {
      const reply = await window.LocalLP.callGeminiDirect(
        key,
        state.model,
        "Reply with the single word: READY"
      );
      state.apiKey = key;
      state.keyVerified = true;
      sessionStorage.setItem("gemini_api_key", key);
      updateApiStatusUI();
      setBanner(
        `✅ Connected directly to Google Gemini (${state.model}). Response: ${reply.slice(0, 30)} — Word Problem Solver and AI Assistant are ready!`,
        "ok"
      );
      return;
    }
    const res = await fetch("/api/verify-key", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ api_key: key, model: state.model }),
    });
    const data = await res.json();
    if (!res.ok) {
      state.keyVerified = false;
      el("apiStatusPill").classList.add("error");
      el("apiStatusText").textContent = "Invalid API Key";
      setBanner(data.detail || "API key verification failed.", "err");
      return;
    }
    state.apiKey = key;
    state.keyVerified = true;
    sessionStorage.setItem("gemini_api_key", key);
    updateApiStatusUI();
    setBanner(`✅ ${data.message} — You can now run the Word Problem Solver and Gemini AI Assistant!`, "ok");
  } catch (err) {
    state.keyVerified = false;
    el("apiStatusPill").classList.add("error");
    el("apiStatusText").textContent = "Invalid API Key";
    setBanner(`Verification request failed: ${err.message}`, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "Submit API Key";
  }
}

async function formulateWithGoogleApi() {
  const prompt = el("nlPromptInput").value.trim();
  if (!prompt) {
    el("nlPromptInput").focus();
    return;
  }
  const key = getEffectiveApiKey();
  if (!key && !state.envKeyConfigured) {
    setBanner("Please submit your Google Gemini API key in the top bar first.", "err");
    el("apiKeyInput").focus();
    return;
  }

  const btn = el("nlSolveBtn");
  const resultBox = el("nlResultBox");
  btn.disabled = true;
  btn.textContent = "Formulating with Gemini...";
  resultBox.classList.add("hidden");

  try {
    let data;
    if (!state.backendAvailable && window.LocalLP) {
      const sysPrompt =
        'Convert the production planning word problem into ONLY a valid JSON object: ' +
        '{"problem_name":"Short_Name","currency":"$","variable_type":"Continuous","products":[{"name":"A","symbol":"x1","profit":40,"min_qty":0,"max_qty":null}],"constraints":[{"name":"Machine","coefficients":[2,1],"sense":"<=","rhs":100,"unit":"hrs"}],"summary":"1 sentence summary."}';
      const raw = await window.LocalLP.callGeminiDirect(key, state.model, prompt, sysPrompt, "application/json");
      const spec = JSON.parse(raw.replace(/```json|```/g, "").trim());
      const formulated = {
        problem_name: spec.problem_name || "AI_Production_Plan",
        variable_type: String(spec.variable_type || "Continuous").toLowerCase() === "integer" ? "Integer" : "Continuous",
        currency: spec.currency || "$",
        products: spec.products || [],
        constraints: spec.constraints || [],
      };
      const sol = window.LocalLP.solveProductionLP(formulated);
      if (sol.status !== "success") throw new Error(sol.detail || "Could not solve formulated LP.");
      let explanation = spec.summary || "Solved using browser Simplex engine.";
      try {
        explanation = await window.LocalLP.callGeminiDirect(
          key,
          state.model,
          `Summarize this LP optimization result in 3-5 clear bullet points (optimal variables, max profit, binding/slack constraints, shadow price advice):\n\n${sol.console_output}`
        );
      } catch (_ignore) {}
      data = { model: state.model, formulated_problem: formulated, solution: sol, explanation };
    } else {
      const res = await fetch("/api/ai/formulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, api_key: key || null, model: state.model }),
      });
      data = await res.json();
      if (!res.ok) {
        resultBox.textContent = `Error: ${data.detail || "Could not formulate LP."}`;
        resultBox.classList.remove("hidden");
        return;
      }
    }
    if (key) state.keyVerified = true;
    updateApiStatusUI();

    // Load formulated LP right into the studio!
    state.activePresetId = "";
    state.problem = data.formulated_problem;
    el("currencySelect").value = state.problem.currency || "$";
    el("varTypeSelect").value = state.problem.variable_type || "Continuous";
    renderPresetPills();
    renderProblemTables();
    renderSliders();
    state.solution = data.solution;
    renderSolution(data.solution);

    resultBox.textContent = `✅ Solved via PuLP (${data.model}):\n\n${data.explanation}`;
    resultBox.classList.remove("hidden");
  } catch (err) {
    resultBox.textContent = `Request failed: ${err.message}`;
    resultBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "✨ Formulate & Run with Google API";
  }
}

function appendChatMessage(role, text, toolCalls = []) {
  const feed = el("chatFeed");
  const msg = document.createElement("div");
  msg.className = `chat-msg ${role}`;
  const toolBadges = (toolCalls || [])
    .map((tc) => `<div class="tool-badge">⚙ PuLP tool called: ${escapeHtml(tc.name)}</div>`)
    .join("");
  msg.innerHTML = `
    <div class="chat-role">${role === "user" ? "You" : `Gemini (${escapeHtml(state.model)})`}</div>
    <div class="chat-bubble">${toolBadges}${escapeHtml(text)}</div>
  `;
  feed.appendChild(msg);
  feed.scrollTop = feed.scrollHeight;
}

async function analyzeCurrentWithGemini() {
  const key = getEffectiveApiKey();
  if (!key && !state.envKeyConfigured) {
    setBanner("Please submit your Google Gemini API key in the top bar first.", "err");
    el("apiKeyInput").focus();
    return;
  }

  const btn = el("analyzeNowBtn");
  btn.disabled = true;
  btn.textContent = "Analyzing...";
  appendChatMessage("user", "Analyze the current PuLP production planning solution.");

  try {
    let analysisText;
    if (!state.backendAvailable && window.LocalLP) {
      const sol = window.LocalLP.solveProductionLP(state.problem);
      analysisText = await window.LocalLP.callGeminiDirect(
        key,
        state.model,
        `You are an Operations Research tutor analyzing this exact LP output. Do not invent numbers:\n\n${sol.console_output}\n\nProvide: 1) Optimal decision variables & max profit, 2) Binding vs non-binding constraints, 3) Shadow price interpretation, 4) #1 actionable recommendation.`
      );
    } else {
      const res = await fetch("/api/ai/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          problem: state.problem,
          api_key: key || null,
          model: state.model,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        appendChatMessage("assistant", `Error: ${data.detail || "Analysis failed."}`);
        return;
      }
      analysisText = data.analysis;
    }
    if (key) state.keyVerified = true;
    updateApiStatusUI();
    state.chatHistory.push({ role: "user", text: "Analyze the current PuLP solution." });
    state.chatHistory.push({ role: "assistant", text: analysisText });
    appendChatMessage("assistant", analysisText);
  } catch (err) {
    appendChatMessage("assistant", `Network error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "⚡ Analyze Current Solution";
  }
}

async function sendChatMessage(message) {
  const key = getEffectiveApiKey();
  if (!key && !state.envKeyConfigured) {
    setBanner("Please submit your Google Gemini API key in the top bar first.", "err");
    el("apiKeyInput").focus();
    return;
  }

  appendChatMessage("user", message);
  const sendBtn = el("chatSendBtn");
  sendBtn.disabled = true;
  sendBtn.textContent = "...";

  try {
    let replyText;
    let toolCalls = [];
    if (!state.backendAvailable && window.LocalLP) {
      const sol = window.LocalLP.solveProductionLP(state.problem);
      const historyText = state.chatHistory
        .slice(-6)
        .map((m) => `${m.role === "user" ? "User" : "Assistant"}: ${m.text}`)
        .join("\n");
      replyText = await window.LocalLP.callGeminiDirect(
        key,
        state.model,
        `${historyText ? historyText + "\n\n" : ""}User: ${message}`,
        `You are an Operations Research & PuLP LP tutor for Practical 3. Current solved model:\n${sol.console_output}`
      );
    } else {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message,
          current_problem: state.problem,
          history: state.chatHistory.slice(-8),
          api_key: key || null,
          model: state.model,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        appendChatMessage("assistant", `Error: ${data.detail || "Chat request failed."}`);
        return;
      }
      replyText = data.reply;
      toolCalls = data.tool_calls;
    }
    if (key) state.keyVerified = true;
    updateApiStatusUI();
    state.chatHistory.push({ role: "user", text: message });
    state.chatHistory.push({ role: "assistant", text: replyText });
    appendChatMessage("assistant", replyText, toolCalls);
  } catch (err) {
    appendChatMessage("assistant", `Network error: ${err.message}`);
  } finally {
    sendBtn.disabled = false;
    sendBtn.textContent = "Send";
  }
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function escapeAttr(str) {
  return escapeHtml(str).replace(/'/g, "&#39;");
}

init();
