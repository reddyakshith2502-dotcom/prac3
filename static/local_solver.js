/* Standalone client-side LP solver, 2D feasible region, PuLP codegen & ProductionAgent
 * Used automatically when hosted on static GitHub Pages (no FastAPI backend).
 * Matches pulp_production_planner/lp_solver.py and production_agent.py outputs 1-to-1.
 */
(function (global) {
  "use strict";

  const PRESETS = [
    {
      id: "classic_furniture",
      name: "Classic Factory (2 Products)",
      description:
        "Default Practical 3 ProductionAgent problem: maximize profit producing Product A and Product B subject to Machine Hours and Labor Hours constraints.",
      problem_name: "Production",
      currency: "$",
      variable_type: "Continuous",
      products: [
        { name: "A", symbol: "A", profit: 40, min_qty: 0, max_qty: null },
        { name: "B", symbol: "B", profit: 30, min_qty: 0, max_qty: null },
      ],
      constraints: [
        { name: "Machine", coefficients: [2, 1], sense: "<=", rhs: 100, unit: "hrs" },
        { name: "Labor", coefficients: [1, 2], sense: "<=", rhs: 80, unit: "hrs" },
      ],
    },
    {
      id: "electronics_3var",
      name: "Electronics Plant (3 Products)",
      description:
        "Multi-product production plan for Smartphones, Tablets, and Laptops under CNC Machining, Assembly Labor, and Quality Testing limits.",
      problem_name: "Electronics_Production_Planning",
      currency: "$",
      variable_type: "Integer",
      products: [
        { name: "Smartphones", symbol: "x1", profit: 180, min_qty: 0, max_qty: 60 },
        { name: "Tablets", symbol: "x2", profit: 260, min_qty: 0, max_qty: 40 },
        { name: "Laptops", symbol: "x3", profit: 420, min_qty: 0, max_qty: 25 },
      ],
      constraints: [
        { name: "Machine Hours", coefficients: [2, 3.5, 6], sense: "<=", rhs: 240, unit: "hrs" },
        { name: "Labor Hours", coefficients: [1.5, 2.5, 4], sense: "<=", rhs: 180, unit: "hrs" },
        { name: "QA Testing Hours", coefficients: [0.5, 1, 1.5], sense: "<=", rhs: 65, unit: "hrs" },
      ],
    },
    {
      id: "bakery_demand",
      name: "Artisan Bakery (Demand Cap)",
      description:
        "Maximize profit from Cakes and Pastries with Oven Machine time, Baker Labor, and a daily market demand cap on Cakes.",
      problem_name: "Bakery_Production_Plan",
      currency: "$",
      variable_type: "Continuous",
      products: [
        { name: "Cakes", symbol: "x1", profit: 25, min_qty: 0, max_qty: 30 },
        { name: "Pastries", symbol: "x2", profit: 15, min_qty: 0, max_qty: null },
      ],
      constraints: [
        { name: "Oven Machine Time", coefficients: [3, 1], sense: "<=", rhs: 110, unit: "hrs" },
        { name: "Baker Labor Time", coefficients: [2, 2], sense: "<=", rhs: 100, unit: "hrs" },
      ],
    },
    {
      id: "metal_workshop",
      name: "Metal Workshop (Min Order)",
      description:
        "Gears and Valves with Machine, Labor, and a minimum contract commitment demonstrating >= constraints.",
      problem_name: "Metal_Workshop_LP",
      currency: "$",
      variable_type: "Continuous",
      products: [
        { name: "Gears", symbol: "x1", profit: 55, min_qty: 0, max_qty: null },
        { name: "Valves", symbol: "x2", profit: 45, min_qty: 0, max_qty: null },
      ],
      constraints: [
        { name: "Lathe Machine Hours", coefficients: [3, 2], sense: "<=", rhs: 180, unit: "hrs" },
        { name: "Assembly Labor Hours", coefficients: [2, 3], sense: "<=", rhs: 160, unit: "hrs" },
        { name: "Min Contract Order", coefficients: [1, 1], sense: ">=", rhs: 40, unit: "units" },
      ],
    },
  ];

  function safeName(name, fallback) {
    let cleaned = String(name || "")
      .trim()
      .replace(/[^a-zA-Z0-9_]/g, "_")
      .split("_")
      .filter(Boolean)
      .join("_");
    if (!cleaned) return fallback;
    if (/^\d/.test(cleaned)) return "v_" + cleaned;
    return cleaned;
  }

  function formatNum(val, decimals = 4) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "None";
    const r = Number(Number(val).toFixed(decimals));
    if (Math.abs(r) < 1e-9) return "0";
    if (Number.isInteger(r)) return String(r);
    return r.toFixed(decimals).replace(/\.?0+$/, "");
  }

  function formatMoneyPlain(val, cur) {
    return `${cur}${Number(val).toLocaleString(undefined, {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    })}`;
  }

  // Two-phase revised/tableau Simplex for Maximize c^T x subject to A x (<=, >=, =) b, x >= 0
  function solveSimplex(c, rawRows) {
    const EPS = 1e-9;
    const n = c.length;
    // Ensure non-negative RHS by flipping rows when needed
    const rows = rawRows.map((r) => {
      let coeffs = r.coeffs.slice();
      let sense = r.sense;
      let rhs = r.rhs;
      if (rhs < -EPS) {
        coeffs = coeffs.map((v) => -v);
        rhs = -rhs;
        if (sense === "<=") sense = ">=";
        else if (sense === ">=") sense = "<=";
      }
      return { coeffs, sense, rhs, isUser: Boolean(r.isUser), userIdx: r.userIdx };
    });

    const m = rows.length;
    // Build column indices: [0..n-1] decision, slacks/surplus, artificials
    const slackIdx = [];
    const artIdx = [];
    let numCols = n;

    for (let i = 0; i < m; i++) {
      if (rows[i].sense === "<=") {
        slackIdx.push({ row: i, col: numCols++, sign: 1 });
      } else if (rows[i].sense === ">=") {
        slackIdx.push({ row: i, col: numCols++, sign: -1 });
        artIdx.push({ row: i, col: numCols++ });
      } else {
        artIdx.push({ row: i, col: numCols++ });
      }
    }

    const totalCols = numCols + 1; // + RHS
    const T = Array.from({ length: m + 1 }, () => new Array(totalCols).fill(0));
    const basis = new Array(m).fill(-1);

    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) T[i][j] = rows[i].coeffs[j];
      T[i][numCols] = rows[i].rhs;
    }
    slackIdx.forEach((s) => {
      T[s.row][s.col] = s.sign;
      if (s.sign === 1) basis[s.row] = s.col;
    });
    artIdx.forEach((a) => {
      T[a.row][a.col] = 1;
      basis[a.row] = a.col;
    });

    function pivot(pr, pc) {
      const piv = T[pr][pc];
      for (let j = 0; j < totalCols; j++) T[pr][j] /= piv;
      for (let i = 0; i <= m; i++) {
        if (i === pr) continue;
        const factor = T[i][pc];
        if (Math.abs(factor) < 1e-12) continue;
        for (let j = 0; j < totalCols; j++) T[i][j] -= factor * T[pr][j];
      }
      basis[pr] = pc;
    }

    function runSimplex(maxCols, maxIter = 500) {
      for (let iter = 0; iter < maxIter; iter++) {
        // Most negative reduced cost in objective row (row m)
        let enterCol = -1;
        let minVal = -1e-7;
        for (let j = 0; j < maxCols; j++) {
          if (T[m][j] < minVal) {
            minVal = T[m][j];
            enterCol = j;
          }
        }
        if (enterCol === -1) return "Optimal";

        // Minimum ratio test (Bland-friendly tie break)
        let leaveRow = -1;
        let minRatio = Infinity;
        for (let i = 0; i < m; i++) {
          const a = T[i][enterCol];
          if (a > 1e-8) {
            const ratio = Math.max(0, T[i][numCols]) / a;
            if (ratio < minRatio - 1e-10 || (Math.abs(ratio - minRatio) <= 1e-10 && basis[i] < basis[leaveRow])) {
              minRatio = ratio;
              leaveRow = i;
            }
          }
        }
        if (leaveRow === -1) return "Unbounded";
        pivot(leaveRow, enterCol);
      }
      return "Not Solved";
    }

    // Phase 1 if artificial variables exist
    const artCols = new Set(artIdx.map((a) => a.col));
    if (artIdx.length > 0) {
      // Minimize sum(artificials) <=> Maximize -sum(artificials) => row m has +1 for artificials
      for (let j = 0; j < totalCols; j++) T[m][j] = 0;
      artIdx.forEach((a) => {
        T[m][a.col] = 1;
      });
      // Eliminate artificials from objective row
      artIdx.forEach((a) => {
        for (let j = 0; j < totalCols; j++) T[m][j] -= T[a.row][j];
      });
      const p1 = runSimplex(numCols, 600);
      if (p1 !== "Optimal" || Math.abs(T[m][numCols]) > 1e-5) {
        return { status: "Infeasible" };
      }
      // Drive any remaining artificial vars out of basis
      for (let i = 0; i < m; i++) {
        if (artCols.has(basis[i])) {
          let swapped = false;
          for (let j = 0; j < numCols; j++) {
            if (!artCols.has(j) && Math.abs(T[i][j]) > 1e-8) {
              pivot(i, j);
              swapped = true;
              break;
            }
          }
          if (!swapped) {
            // Redundant row
          }
        }
      }
    }

    // Phase 2: Maximize c^T x  => row m: -c^T x + Z = 0
    for (let j = 0; j < totalCols; j++) T[m][j] = 0;
    for (let j = 0; j < n; j++) T[m][j] = -c[j];
    // Eliminate basic columns from objective row
    for (let i = 0; i < m; i++) {
      const bc = basis[i];
      if (bc >= 0 && Math.abs(T[m][bc]) > 1e-12) {
        const factor = T[m][bc];
        for (let j = 0; j < totalCols; j++) T[m][j] -= factor * T[i][j];
      }
    }

    // Only allow non-artificial columns to enter
    const activeMaxCols = numCols;
    // Set artificial reduced costs to huge positive so they never re-enter
    artCols.forEach((ac) => (T[m][ac] = 1e12));

    const p2 = runSimplex(activeMaxCols, 600);
    if (p2 !== "Optimal") return { status: p2 };

    const x = new Array(n).fill(0);
    for (let i = 0; i < m; i++) {
      if (basis[i] >= 0 && basis[i] < n) {
        x[basis[i]] = Math.max(0, T[i][numCols]);
      }
    }
    const obj = T[m][numCols];

    // Extract shadow prices (dual values) for slack/surplus columns of original rows
    const shadowByUserIdx = {};
    slackIdx.forEach((s) => {
      const r = rows[s.row];
      if (r.isUser) {
        const origFlipped = rawRows[s.row].rhs < -EPS;
        let pi = T[m][s.col] * s.sign;
        if (origFlipped) pi = -pi;
        shadowByUserIdx[r.userIdx] = Math.abs(pi) < 1e-9 ? 0 : pi;
      }
    });

    const reducedCosts = new Array(n).fill(0);
    for (let j = 0; j < n; j++) {
      reducedCosts[j] = Math.abs(T[m][j]) < 1e-9 ? 0 : -T[m][j];
    }

    return { status: "Optimal", x, obj, shadowByUserIdx, reducedCosts };
  }

  // Solve LP with variable min/max bounds via shifting x = x' + min_qty
  function solveBoundedLP(products, constraints) {
    const n = products.length;
    const minShift = products.map((p) => Number(p.min_qty || 0));
    const c = products.map((p) => Number(p.profit || 0));
    const baseObj = c.reduce((acc, ci, i) => acc + ci * minShift[i], 0);

    const rows = constraints.map((con, idx) => {
      const shiftSum = con.coefficients.reduce((acc, a, i) => acc + Number(a) * minShift[i], 0);
      return {
        coeffs: con.coefficients.map(Number),
        sense: con.sense === "==" ? "=" : con.sense,
        rhs: Number(con.rhs) - shiftSum,
        isUser: true,
        userIdx: idx,
      };
    });

    products.forEach((p, i) => {
      if (p.max_qty !== null && p.max_qty !== undefined && p.max_qty !== "") {
        const coeffs = new Array(n).fill(0);
        coeffs[i] = 1;
        rows.push({
          coeffs,
          sense: "<=",
          rhs: Number(p.max_qty) - minShift[i],
          isUser: false,
          userIdx: -1,
        });
      }
    });

    const sol = solveSimplex(c, rows);
    if (sol.status !== "Optimal") return sol;

    const x = sol.x.map((v, i) => v + minShift[i]);
    const obj = sol.obj + baseObj;
    return {
      status: "Optimal",
      x,
      obj,
      shadowByUserIdx: sol.shadowByUserIdx,
      reducedCosts: sol.reducedCosts,
    };
  }

  // Lightweight branch-and-bound for Integer LPs (ILP)
  function solveBoundedILP(products, constraints) {
    let best = null;
    let nodes = 0;
    const MAX_NODES = 1200;

    function branch(extraBounds) {
      if (++nodes > MAX_NODES) return;
      const mergedProducts = products.map((p, i) => {
        const b = extraBounds[i] || {};
        return {
          ...p,
          min_qty: b.min !== undefined ? Math.max(Number(p.min_qty || 0), b.min) : Number(p.min_qty || 0),
          max_qty:
            b.max !== undefined
              ? p.max_qty === null || p.max_qty === undefined || p.max_qty === ""
                ? b.max
                : Math.min(Number(p.max_qty), b.max)
              : p.max_qty,
        };
      });
      for (const mp of mergedProducts) {
        if (mp.max_qty !== null && mp.max_qty !== undefined && mp.max_qty < mp.min_qty - 1e-9) return;
      }

      const rel = solveBoundedLP(mergedProducts, constraints);
      if (rel.status !== "Optimal") return;
      if (best && rel.obj <= best.obj + 1e-7) return;

      // Check integrality
      let fracIdx = -1;
      let maxFrac = 1e-5;
      rel.x.forEach((v, i) => {
        const frac = Math.abs(v - Math.round(v));
        if (frac > maxFrac) {
          maxFrac = frac;
          fracIdx = i;
        }
      });

      if (fracIdx === -1) {
        best = {
          status: "Optimal",
          x: rel.x.map((v) => Math.round(v)),
          obj: rel.x.reduce((acc, v, i) => acc + Math.round(v) * Number(products[i].profit || 0), 0),
          shadowByUserIdx: {},
          reducedCosts: null,
        };
        return;
      }

      const val = rel.x[fracIdx];
      const left = extraBounds.map((b) => ({ ...(b || {}) }));
      left[fracIdx] = { ...(left[fracIdx] || {}), max: Math.floor(val) };
      branch(left);

      const right = extraBounds.map((b) => ({ ...(b || {}) }));
      right[fracIdx] = { ...(right[fracIdx] || {}), min: Math.ceil(val) };
      branch(right);
    }

    branch(products.map(() => ({})));
    if (!best) {
      const rel = solveBoundedLP(products, constraints);
      return rel.status === "Unbounded" ? { status: "Unbounded" } : { status: "Infeasible" };
    }
    return best;
  }

  function intersect(a1, b1, c1, a2, b2, c2) {
    const det = a1 * b2 - a2 * b1;
    if (Math.abs(det) < 1e-12) return null;
    return [(c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det];
  }

  function compute2DGeometry(products, constraints, optimalPt) {
    if (products.length !== 2) return null;
    const lines = [];
    constraints.forEach((c, idx) => {
      const a = Number(c.coefficients[0]);
      const b = Number(c.coefficients[1]);
      if (Math.abs(a) < 1e-12 && Math.abs(b) < 1e-12) return;
      lines.push({
        name: c.name,
        a,
        b,
        sense: c.sense === "==" ? "=" : c.sense,
        rhs: Number(c.rhs),
        unit: c.unit || "",
        is_bound: false,
        color_index: idx,
      });
    });

    const min0 = Number(products[0].min_qty || 0);
    const min1 = Number(products[1].min_qty || 0);
    const halfplanes = lines.map((ln) => [ln.a, ln.b, ln.sense, ln.rhs]);
    halfplanes.push([1, 0, ">=", min0]);
    halfplanes.push([0, 1, ">=", min1]);

    if (products[0].max_qty !== null && products[0].max_qty !== undefined && products[0].max_qty !== "") {
      const mx = Number(products[0].max_qty);
      lines.push({ name: `Max ${products[0].name}`, a: 1, b: 0, sense: "<=", rhs: mx, unit: "units", is_bound: true, color_index: lines.length });
      halfplanes.push([1, 0, "<=", mx]);
    }
    if (products[1].max_qty !== null && products[1].max_qty !== undefined && products[1].max_qty !== "") {
      const my = Number(products[1].max_qty);
      lines.push({ name: `Max ${products[1].name}`, a: 0, b: 1, sense: "<=", rhs: my, unit: "units", is_bound: true, color_index: lines.length });
      halfplanes.push([0, 1, "<=", my]);
    }

    const xs = [10, min0 + 10];
    const ys = [10, min1 + 10];
    halfplanes.forEach(([a, b, , rhs]) => {
      if (Math.abs(a) > 1e-9 && rhs / a > 0) xs.push(rhs / a);
      if (Math.abs(b) > 1e-9 && rhs / b > 0) ys.push(rhs / b);
    });
    if (optimalPt) {
      xs.push(Math.max(optimalPt[0] * 1.25, 10));
      ys.push(Math.max(optimalPt[1] * 1.25, 10));
    }
    const maxX = Math.max(...xs) * 1.15;
    const maxY = Math.max(...ys) * 1.15;
    const clipPlanes = [...halfplanes, [1, 0, "<=", maxX * 2], [0, 1, "<=", maxY * 2]];

    function isFeas(px, py, planes) {
      const eps = 1e-6;
      for (const [a, b, sense, rhs] of planes) {
        const v = a * px + b * py;
        const tol = eps * Math.max(1, Math.abs(rhs));
        if (sense === "<=" && v > rhs + tol) return false;
        if (sense === ">=" && v < rhs - tol) return false;
        if (sense === "=" && Math.abs(v - rhs) > tol) return false;
      }
      return true;
    }

    function dedupe(pts) {
      const out = [];
      for (const p of pts) {
        if (!out.some((u) => Math.abs(p[0] - u[0]) < 1e-5 && Math.abs(p[1] - u[1]) < 1e-5)) {
          out.push(p);
        }
      }
      return out;
    }

    const corners = [];
    for (let i = 0; i < halfplanes.length; i++) {
      for (let j = i + 1; j < halfplanes.length; j++) {
        const pt = intersect(halfplanes[i][0], halfplanes[i][1], halfplanes[i][3], halfplanes[j][0], halfplanes[j][1], halfplanes[j][3]);
        if (pt && isFeas(pt[0], pt[1], halfplanes)) corners.push(pt);
      }
    }
    const polyPts = [];
    for (let i = 0; i < clipPlanes.length; i++) {
      for (let j = i + 1; j < clipPlanes.length; j++) {
        const pt = intersect(clipPlanes[i][0], clipPlanes[i][1], clipPlanes[i][3], clipPlanes[j][0], clipPlanes[j][1], clipPlanes[j][3]);
        if (pt && isFeas(pt[0], pt[1], clipPlanes)) polyPts.push(pt);
      }
    }
    const uPoly = dedupe(polyPts);
    if (uPoly.length >= 3) {
      const cx = uPoly.reduce((s, p) => s + p[0], 0) / uPoly.length;
      const cy = uPoly.reduce((s, p) => s + p[1], 0) / uPoly.length;
      uPoly.sort((a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx));
    }

    const p0 = Number(products[0].profit);
    const p1 = Number(products[1].profit);
    const cornerRows = dedupe(corners)
      .map(([x, y]) => ({
        x: Number(x.toFixed(4)),
        y: Number(y.toFixed(4)),
        profit: Number((p0 * x + p1 * y).toFixed(4)),
        is_optimal: Boolean(optimalPt && Math.abs(x - optimalPt[0]) < 1e-4 && Math.abs(y - optimalPt[1]) < 1e-4),
      }))
      .sort((a, b) => b.profit - a.profit);

    return {
      x_label: products[0].name,
      y_label: products[1].name,
      x_profit: p0,
      y_profit: p1,
      max_x: Number(maxX.toFixed(4)),
      max_y: Number(maxY.toFixed(4)),
      lines,
      polygon: uPoly.map(([x, y]) => ({ x: Number(x.toFixed(4)), y: Number(y.toFixed(4)) })),
      corners: cornerRows,
      optimal: optimalPt ? { x: Number(optimalPt[0].toFixed(4)), y: Number(optimalPt[1].toFixed(4)) } : null,
    };
  }

  function generateCode(problemName, products, constraints, variableType, currency) {
    const cat = String(variableType).toLowerCase() === "integer" ? "Integer" : "Continuous";
    const lines = [
      "import pulp",
      "",
      "# Create the LP maximization problem",
      `prob = pulp.LpProblem("${safeName(problemName, "Production_Planning")}", pulp.LpMaximize)`,
      "",
      "# Define decision variables",
    ];
    const vnames = [];
    products.forEach((p, i) => {
      let vn = safeName(p.name, `x${i + 1}`);
      if (vnames.includes(vn)) vn = `${vn}_${i + 1}`;
      vnames.push(vn);
      const lb = formatNum(p.min_qty || 0);
      const ub = p.max_qty !== null && p.max_qty !== undefined && p.max_qty !== "" ? formatNum(p.max_qty) : "None";
      lines.push(`${vn} = pulp.LpVariable("${vn}", lowBound=${lb}, upBound=${ub}, cat="${cat}")`);
    });
    lines.push("", "# Objective function: Maximize Total Profit");
    lines.push(`prob += ${products.map((p, i) => `${formatNum(p.profit)} * ${vnames[i]}`).join(" + ")}, "Total_Profit"`);
    lines.push("", "# Resource constraints (Machine, Labor, etc.)");
    constraints.forEach((c, j) => {
      const terms = [];
      c.coefficients.forEach((coeff, i) => {
        if (Math.abs(Number(coeff)) > 1e-12) terms.push(`${formatNum(coeff)} * ${vnames[i]}`);
      });
      const op = c.sense === "=" ? "==" : c.sense;
      lines.push(`prob += ${terms.join(" + ") || "0"} ${op} ${formatNum(c.rhs)}, "${safeName(c.name, `Constraint_${j + 1}`)}"`);
    });
    lines.push(
      "",
      "# Solve using PuLP's CBC solver",
      "status = prob.solve(pulp.PULP_CBC_CMD(msg=False))",
      "",
      "# Print optimal results",
      'print("Status:", pulp.LpStatus[status])',
      'print("\\nOptimal Decision Variable Values:")',
      "for var in prob.variables():",
      '    print(f"  {var.name} = {var.varValue:.4f}")',
      "",
      `print(f"\\nMaximum Profit (Objective Value): ${currency}{pulp.value(prob.objective):,.2f}")`,
      "",
      'print("\\nConstraint Summary:")',
      "for name, constraint in prob.constraints.items():",
      "    rhs = -constraint.constant",
      "    lhs = rhs + constraint.slack if constraint.sense == -1 else rhs - constraint.slack",
      "    slack = 0.0 if abs(constraint.slack) < 1e-9 else constraint.slack",
      '    print(f"  {name}: Used={lhs:.2f}, Limit={rhs:.2f}, Slack={slack:.2f}")'
    );
    return lines.join("\n");
  }

  function solveProductionLP(problem) {
    const products = (problem.products || []).map((p, i) => ({
      name: String(p.name || `Product_${i + 1}`).trim() || `Product_${i + 1}`,
      symbol: String(p.symbol || `x${i + 1}`),
      profit: Number(p.profit || 0),
      min_qty: Number(p.min_qty || 0),
      max_qty: p.max_qty === null || p.max_qty === undefined || p.max_qty === "" ? null : Number(p.max_qty),
    }));
    const constraints = (problem.constraints || []).map((c, j) => ({
      name: String(c.name || `Constraint_${j + 1}`).trim() || `Constraint_${j + 1}`,
      coefficients: (c.coefficients || []).map((v) => Number(v || 0)),
      sense: c.sense === "==" ? "=" : String(c.sense || "<=").trim(),
      rhs: Number(c.rhs || 0),
      unit: String(c.unit || "").trim(),
    }));
    const problemName = problem.problem_name || "Production";
    const variableType = String(problem.variable_type || "Continuous").toLowerCase() === "integer" ? "Integer" : "Continuous";
    const currency = problem.currency || "$";

    if (products.length < 1) return { status: "error", detail: "Please add at least one product." };
    if (constraints.length < 1) return { status: "error", detail: "Please add at least one constraint." };
    for (const p of products) {
      if (p.min_qty < 0) return { status: "error", detail: `Minimum quantity for '${p.name}' cannot be negative.` };
      if (p.max_qty !== null && p.max_qty < p.min_qty) {
        return { status: "error", detail: `Maximum quantity for '${p.name}' must be >= minimum (${p.min_qty}).` };
      }
    }

    const sol =
      variableType === "Integer"
        ? solveBoundedILP(products, constraints)
        : solveBoundedLP(products, constraints);

    const isOptimal = sol.status === "Optimal";
    const objVal = isOptimal ? Number(sol.obj.toFixed(4)) : null;

    const decisionVariables = products.map((p, i) => {
      const val = isOptimal ? Number(sol.x[i].toFixed(4)) : null;
      const contrib = isOptimal ? Number((val * p.profit).toFixed(4)) : null;
      const share = isOptimal && objVal && Math.abs(objVal) > 1e-9 ? Number(((contrib / objVal) * 100).toFixed(2)) : 0;
      return {
        name: p.name,
        var_name: safeName(p.name, `x${i + 1}`),
        symbol: p.symbol,
        profit_per_unit: p.profit,
        optimal_value: val,
        profit_contribution: contrib,
        profit_share_pct: share,
        reduced_cost: isOptimal && variableType === "Continuous" && sol.reducedCosts ? Number(sol.reducedCosts[i].toFixed(4)) : null,
        min_qty: p.min_qty,
        max_qty: p.max_qty,
      };
    });

    const constraintResults = constraints.map((c, j) => {
      if (!isOptimal) {
        return {
          name: c.name,
          coefficients: c.coefficients,
          sense: c.sense,
          rhs: c.rhs,
          unit: c.unit,
          used: null,
          slack: null,
          is_binding: false,
          utilization_pct: null,
          shadow_price: null,
        };
      }
      const used = c.coefficients.reduce((acc, coeff, i) => acc + coeff * sol.x[i], 0);
      const slack = c.sense === "<=" ? c.rhs - used : c.sense === ">=" ? used - c.rhs : Math.abs(c.rhs - used);
      const isBinding = Math.abs(slack) < 1e-4;
      const util = Math.abs(c.rhs) > 1e-9 ? (used / c.rhs) * 100 : isBinding ? 100 : 0;
      const spRaw = variableType === "Continuous" ? sol.shadowByUserIdx[j] : undefined;
      return {
        name: c.name,
        coefficients: c.coefficients,
        sense: c.sense,
        rhs: c.rhs,
        unit: c.unit,
        used: Number(used.toFixed(4)),
        slack: Number((Math.abs(slack) < 1e-9 ? 0 : slack).toFixed(4)),
        is_binding: isBinding,
        utilization_pct: Number(util.toFixed(2)),
        shadow_price: spRaw !== undefined ? Number(spRaw.toFixed(4)) : null,
      };
    });

    const objFormula = products.map((p) => `${formatNum(p.profit)}${p.symbol}`).join(" + ");
    const constraintFormulas = constraints.map((c) => {
      const lhs = c.coefficients
        .map((coeff, i) => (Math.abs(coeff) > 1e-12 ? `${formatNum(coeff)}${products[i].symbol}` : null))
        .filter(Boolean)
        .join(" + ") || "0";
      const sym = c.sense === "<=" ? "≤" : c.sense === ">=" ? "≥" : "=";
      return `${lhs} ${sym} ${formatNum(c.rhs)}${c.unit ? " " + c.unit : ""}  (${c.name})`;
    });

    const consoleLines = [
      "==========================================================",
      "  Practical 3: PuLP Production Planning Optimization",
      "  Mode: Live Browser Simplex Engine (Matches PuLP CBC)",
      "==========================================================",
      `Status: ${sol.status}`,
      `Variable Type: ${variableType}`,
      "",
      `Objective: Maximize Z = ${objFormula}`,
    ];
    if (isOptimal) {
      consoleLines.push("", "Optimal Decision Variable Values:");
      decisionVariables.forEach((dv) => {
        consoleLines.push(
          `  ${dv.name} (${dv.symbol}) = ${formatNum(dv.optimal_value, 4)} units   [Profit contribution: ${formatMoneyPlain(dv.profit_contribution, currency)}]`
        );
      });
      consoleLines.push("", `Optimal Objective Value (Maximum Profit): ${formatMoneyPlain(objVal, currency)}`, "", "Constraint Usage & Slack:");
      constraintResults.forEach((cr) => {
        const sp = cr.shadow_price !== null ? ` | Shadow Price: ${formatMoneyPlain(cr.shadow_price, currency)}` : "";
        consoleLines.push(
          `  ${cr.name}: ${formatNum(cr.used, 2)} / ${formatNum(cr.rhs, 2)}${cr.unit ? " " + cr.unit : ""} (Slack: ${formatNum(cr.slack, 2)}) [${cr.is_binding ? "BINDING" : "SLACK"}]${sp}`
        );
      });
    } else {
      consoleLines.push("", `No optimal solution found (Status: ${sol.status}).`);
    }

    return {
      status: "success",
      solver_status: sol.status,
      is_optimal: isOptimal,
      pulp_version: "3.3.2 (JS)",
      problem_name: problemName,
      variable_type: variableType,
      currency,
      objective_value: objVal,
      objective_formula: `Maximize Z = ${objFormula}`,
      constraint_formulas: constraintFormulas,
      decision_variables: decisionVariables,
      constraints: constraintResults,
      geometry_2d: compute2DGeometry(products, constraints, isOptimal && products.length === 2 ? [sol.x[0], sol.x[1]] : null),
      console_output: consoleLines.join("\n"),
      python_code: generateCode(problemName, products, constraints, variableType, currency),
    };
  }

  function runProductionAgentCommand(command, currentData) {
    const data = {
      profit_a: 40,
      profit_b: 30,
      machine: 100,
      labor: 80,
      ...(currentData || {}),
    };
    const report = () => {
      const sol = solveProductionLP({
        problem_name: "Production",
        variable_type: "Continuous",
        currency: "$",
        products: [
          { name: "A", symbol: "A", profit: data.profit_a, min_qty: 0, max_qty: null },
          { name: "B", symbol: "B", profit: data.profit_b, min_qty: 0, max_qty: null },
        ],
        constraints: [
          { name: "Machine", coefficients: [2, 1], sense: "<=", rhs: data.machine, unit: "hrs" },
          { name: "Labor", coefficients: [1, 2], sense: "<=", rhs: data.labor, unit: "hrs" },
        ],
      });
      if (!sol.is_optimal) {
        return `No optimal solution found: ${sol.solver_status}`;
      }
      const a = sol.decision_variables[0].optimal_value;
      const b = sol.decision_variables[1].optimal_value;
      const lines = [
        `Produce A = ${Number(a.toPrecision(6))}, B = ${Number(b.toPrecision(6))}`,
        `Maximum profit = ${Number(sol.objective_value.toPrecision(6))}`,
        `Machine hours used = ${Number((2 * a + b).toPrecision(6))} of ${Number(data.machine.toPrecision(6))}`,
        `Labor hours used = ${Number((a + 2 * b).toPrecision(6))} of ${Number(data.labor.toPrecision(6))}`,
      ];
      sol.constraints.forEach((c) => {
        if (c.shadow_price !== null && c.shadow_price > 0) {
          lines.push(`Advice: one more ${c.name.toLowerCase()} hour adds about ${c.shadow_price.toFixed(2)} profit.`);
        }
      });
      return lines.join("\n");
    };

    const parts = String(command || "").trim().toLowerCase().split(/\s+/).filter(Boolean);
    let output;
    if (parts.length === 1 && parts[0] === "solve") {
      output = report();
    } else if (parts.length === 3 && parts[0] === "set" && Object.prototype.hasOwnProperty.call(data, parts[1])) {
      const num = Number(parts[2]);
      if (Number.isNaN(num)) {
        output = "The value must be a number.";
      } else if (!(num >= 0 && Number.isFinite(num))) {
        output = "The value must be zero or more.";
      } else {
        data[parts[1]] = num;
        output = report();
      }
    } else {
      output = "Commands: solve | set <profit_a|profit_b|machine|labor> <number> | exit";
    }

    return { status: "success", command, output, data };
  }

  async function callGeminiDirect(apiKey, model, contents, systemInstruction, responseMimeType) {
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`;
    const body = {
      contents: [{ role: "user", parts: [{ text: contents }] }],
    };
    if (systemInstruction) {
      body.systemInstruction = { parts: [{ text: systemInstruction }] };
    }
    if (responseMimeType) {
      body.generationConfig = { responseMimeType, temperature: 0.1 };
    }
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const json = await res.json();
    if (!res.ok) {
      const msg = (json && json.error && json.error.message) || `HTTP ${res.status}`;
      throw new Error(msg);
    }
    const text =
      (json.candidates &&
        json.candidates[0] &&
        json.candidates[0].content &&
        json.candidates[0].content.parts &&
        json.candidates[0].content.parts.map((p) => p.text || "").join("")) ||
      "";
    return text.trim();
  }

  global.LocalLP = {
    PRESETS,
    solveProductionLP,
    runProductionAgentCommand,
    callGeminiDirect,
  };
})(window);
