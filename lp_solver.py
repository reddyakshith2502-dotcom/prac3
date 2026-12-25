"""Deterministic PuLP Linear Programming solver for Practical 3: Production Planning."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import pulp


PRESET_SCENARIOS: dict[str, dict[str, Any]] = {
    "classic_furniture": {
        "id": "classic_furniture",
        "name": "Classic Factory (2 Products)",
        "description": (
            "Default Practical 3 ProductionAgent problem: maximize profit producing Product A and Product B "
            "subject to Machine Hours and Labor Hours constraints."
        ),
        "problem_name": "Production",
        "currency": "$",
        "variable_type": "Continuous",
        "products": [
            {"name": "A", "symbol": "A", "profit": 40.0, "min_qty": 0.0, "max_qty": None},
            {"name": "B", "symbol": "B", "profit": 30.0, "min_qty": 0.0, "max_qty": None},
        ],
        "constraints": [
            {
                "name": "Machine",
                "coefficients": [2.0, 1.0],
                "sense": "<=",
                "rhs": 100.0,
                "unit": "hrs",
            },
            {
                "name": "Labor",
                "coefficients": [1.0, 2.0],
                "sense": "<=",
                "rhs": 80.0,
                "unit": "hrs",
            },
        ],
    },
    "electronics_3var": {
        "id": "electronics_3var",
        "name": "Electronics Plant (3 Products)",
        "description": (
            "Multi-product production plan for Smartphones, Tablets, and Laptops under "
            "CNC Machining, Assembly Labor, and Quality Testing limits."
        ),
        "problem_name": "Electronics_Production_Planning",
        "currency": "$",
        "variable_type": "Integer",
        "products": [
            {"name": "Smartphones", "symbol": "x1", "profit": 180.0, "min_qty": 0.0, "max_qty": 60.0},
            {"name": "Tablets", "symbol": "x2", "profit": 260.0, "min_qty": 0.0, "max_qty": 40.0},
            {"name": "Laptops", "symbol": "x3", "profit": 420.0, "min_qty": 0.0, "max_qty": 25.0},
        ],
        "constraints": [
            {
                "name": "Machine Hours",
                "coefficients": [2.0, 3.5, 6.0],
                "sense": "<=",
                "rhs": 240.0,
                "unit": "hrs",
            },
            {
                "name": "Labor Hours",
                "coefficients": [1.5, 2.5, 4.0],
                "sense": "<=",
                "rhs": 180.0,
                "unit": "hrs",
            },
            {
                "name": "QA Testing Hours",
                "coefficients": [0.5, 1.0, 1.5],
                "sense": "<=",
                "rhs": 65.0,
                "unit": "hrs",
            },
        ],
    },
    "bakery_demand": {
        "id": "bakery_demand",
        "name": "Artisan Bakery (Demand Cap)",
        "description": (
            "Maximize profit from Cakes and Pastries with Oven Machine time, Baker Labor, "
            "and a daily market demand cap on Cakes."
        ),
        "problem_name": "Bakery_Production_Plan",
        "currency": "$",
        "variable_type": "Continuous",
        "products": [
            {"name": "Cakes", "symbol": "x1", "profit": 25.0, "min_qty": 0.0, "max_qty": 30.0},
            {"name": "Pastries", "symbol": "x2", "profit": 15.0, "min_qty": 0.0, "max_qty": None},
        ],
        "constraints": [
            {
                "name": "Oven Machine Time",
                "coefficients": [3.0, 1.0],
                "sense": "<=",
                "rhs": 110.0,
                "unit": "hrs",
            },
            {
                "name": "Baker Labor Time",
                "coefficients": [2.0, 2.0],
                "sense": "<=",
                "rhs": 100.0,
                "unit": "hrs",
            },
        ],
    },
    "metal_workshop": {
        "id": "metal_workshop",
        "name": "Metal Workshop (Min Order)",
        "description": (
            "Gears and Valves with Machine, Labor, and a minimum contract commitment "
            "demonstrating >= constraints."
        ),
        "problem_name": "Metal_Workshop_LP",
        "currency": "$",
        "variable_type": "Continuous",
        "products": [
            {"name": "Gears", "symbol": "x1", "profit": 55.0, "min_qty": 0.0, "max_qty": None},
            {"name": "Valves", "symbol": "x2", "profit": 45.0, "min_qty": 0.0, "max_qty": None},
        ],
        "constraints": [
            {
                "name": "Lathe Machine Hours",
                "coefficients": [3.0, 2.0],
                "sense": "<=",
                "rhs": 180.0,
                "unit": "hrs",
            },
            {
                "name": "Assembly Labor Hours",
                "coefficients": [2.0, 3.0],
                "sense": "<=",
                "rhs": 160.0,
                "unit": "hrs",
            },
            {
                "name": "Min Contract Order",
                "coefficients": [1.0, 1.0],
                "sense": ">=",
                "rhs": 40.0,
                "unit": "units",
            },
        ],
    },
}


def _safe_name(name: str, fallback: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name.strip())
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    if not cleaned:
        return fallback
    if cleaned[0].isdigit():
        return f"v_{cleaned}"
    return cleaned


def _format_num(value: float | None, decimals: int = 4) -> str:
    if value is None:
        return "None"
    rounded = round(float(value), decimals)
    if abs(rounded) < 1e-9:
        return "0"
    if float(rounded).is_integer():
        return str(int(rounded))
    return f"{rounded:.{decimals}f}".rstrip("0").rstrip(".")


def _line_intersection(
    a1: float, b1: float, c1: float, a2: float, b2: float, c2: float
) -> tuple[float, float] | None:
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-12:
        return None
    x = (c1 * b2 - c2 * b1) / det
    y = (a1 * c2 - a2 * c1) / det
    return (x, y)


def _compute_2d_feasible_region(
    products: list[dict[str, Any]],
    constraints: list[dict[str, Any]],
    optimal_point: tuple[float, float] | None,
) -> dict[str, Any] | None:
    """Compute half-plane intersections and convex hull for 2-variable LP plots."""
    if len(products) != 2:
        return None

    lines: list[dict[str, Any]] = []
    # Explicit constraints
    for idx, c in enumerate(constraints):
        a = float(c["coefficients"][0])
        b = float(c["coefficients"][1])
        rhs = float(c["rhs"])
        if abs(a) < 1e-12 and abs(b) < 1e-12:
            continue
        lines.append(
            {
                "name": c["name"],
                "a": a,
                "b": b,
                "sense": c["sense"],
                "rhs": rhs,
                "unit": c.get("unit", ""),
                "is_bound": False,
                "color_index": idx,
            }
        )

    # Variable lower and upper bounds
    min0 = float(products[0].get("min_qty") or 0.0)
    min1 = float(products[1].get("min_qty") or 0.0)
    max0 = products[0].get("max_qty")
    max1 = products[1].get("max_qty")

    halfplanes: list[tuple[float, float, str, float]] = [
        (ln["a"], ln["b"], ln["sense"], ln["rhs"]) for ln in lines
    ]
    halfplanes.append((1.0, 0.0, ">=", min0))
    halfplanes.append((0.0, 1.0, ">=", min1))

    if max0 is not None:
        max0_f = float(max0)
        lines.append(
            {
                "name": f"Max {products[0]['name']}",
                "a": 1.0,
                "b": 0.0,
                "sense": "<=",
                "rhs": max0_f,
                "unit": "units",
                "is_bound": True,
                "color_index": len(lines),
            }
        )
        halfplanes.append((1.0, 0.0, "<=", max0_f))

    if max1 is not None:
        max1_f = float(max1)
        lines.append(
            {
                "name": f"Max {products[1]['name']}",
                "a": 0.0,
                "b": 1.0,
                "sense": "<=",
                "rhs": max1_f,
                "unit": "units",
                "is_bound": True,
                "color_index": len(lines),
            }
        )
        halfplanes.append((0.0, 1.0, "<=", max1_f))

    # Determine reasonable axis bounds
    x_candidates = [10.0, min0 + 10.0]
    y_candidates = [10.0, min1 + 10.0]
    for a, b, _sense, rhs in halfplanes:
        if abs(a) > 1e-9 and rhs / a > 0:
            x_candidates.append(rhs / a)
        if abs(b) > 1e-9 and rhs / b > 0:
            y_candidates.append(rhs / b)
    if optimal_point is not None:
        x_candidates.append(max(optimal_point[0] * 1.25, 10.0))
        y_candidates.append(max(optimal_point[1] * 1.25, 10.0))

    raw_max_x = max(x_candidates)
    raw_max_y = max(y_candidates)
    max_x = raw_max_x * 1.15
    max_y = raw_max_y * 1.15

    # Include soft bounding box so unbounded feasible regions can still render a clipped polygon
    clip_planes = list(halfplanes) + [
        (1.0, 0.0, "<=", max_x * 2.0),
        (0.0, 1.0, "<=", max_y * 2.0),
    ]

    def _is_feasible(px: float, py: float, planes: list[tuple[float, float, str, float]]) -> bool:
        eps = 1e-6
        for a, b, sense, rhs in planes:
            val = a * px + b * py
            if sense == "<=" and val > rhs + eps * max(1.0, abs(rhs)):
                return False
            if sense == ">=" and val < rhs - eps * max(1.0, abs(rhs)):
                return False
            if sense == "=" and abs(val - rhs) > eps * max(1.0, abs(rhs)):
                return False
        return True

    def _dedupe(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        unique: list[tuple[float, float]] = []
        for px, py in pts:
            if not any(abs(px - ux) < 1e-5 and abs(py - uy) < 1e-5 for ux, uy in unique):
                unique.append((px, py))
        return unique

    # True corner points (without clip box)
    true_corners: list[tuple[float, float]] = []
    for (a1, b1, _s1, c1), (a2, b2, _s2, c2) in combinations(halfplanes, 2):
        pt = _line_intersection(a1, b1, c1, a2, b2, c2)
        if pt is not None and _is_feasible(pt[0], pt[1], halfplanes):
            true_corners.append(pt)
    true_corners = _dedupe(true_corners)

    # Polygon corners (with clip box)
    poly_pts: list[tuple[float, float]] = []
    for (a1, b1, _s1, c1), (a2, b2, _s2, c2) in combinations(clip_planes, 2):
        pt = _line_intersection(a1, b1, c1, a2, b2, c2)
        if pt is not None and _is_feasible(pt[0], pt[1], clip_planes):
            poly_pts.append(pt)
    poly_pts = _dedupe(poly_pts)

    if len(poly_pts) >= 3:
        import math

        cx = sum(p[0] for p in poly_pts) / len(poly_pts)
        cy = sum(p[1] for p in poly_pts) / len(poly_pts)
        poly_pts.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))

    p0 = float(products[0]["profit"])
    p1 = float(products[1]["profit"])

    corner_rows = []
    for px, py in true_corners:
        z = p0 * px + p1 * py
        is_opt = (
            optimal_point is not None
            and abs(px - optimal_point[0]) < 1e-4
            and abs(py - optimal_point[1]) < 1e-4
        )
        corner_rows.append(
            {
                "x": round(px, 4),
                "y": round(py, 4),
                "profit": round(z, 4),
                "is_optimal": is_opt,
            }
        )
    corner_rows.sort(key=lambda r: r["profit"], reverse=True)

    return {
        "x_label": products[0]["name"],
        "y_label": products[1]["name"],
        "x_profit": p0,
        "y_profit": p1,
        "max_x": round(max_x, 4),
        "max_y": round(max_y, 4),
        "lines": lines,
        "polygon": [{"x": round(px, 4), "y": round(py, 4)} for px, py in poly_pts],
        "corners": corner_rows,
        "optimal": (
            {"x": round(optimal_point[0], 4), "y": round(optimal_point[1], 4)}
            if optimal_point is not None
            else None
        ),
    }


def generate_pulp_code(
    problem_name: str,
    products: list[dict[str, Any]],
    constraints: list[dict[str, Any]],
    variable_type: str = "Continuous",
    currency: str = "$",
) -> str:
    """Generate clean, runnable standalone Python PuLP code matching the problem."""
    cat = "Integer" if variable_type.lower() == "integer" else "Continuous"
    lines = [
        "import pulp",
        "",
        f'# Create the LP maximization problem',
        f'prob = pulp.LpProblem("{_safe_name(problem_name, "Production_Planning")}", pulp.LpMaximize)',
        "",
        "# Define decision variables",
    ]
    var_names = []
    for i, prod in enumerate(products):
        vname = _safe_name(prod["name"], f"x{i + 1}")
        if vname in var_names:
            vname = f"{vname}_{i + 1}"
        var_names.append(vname)
        lb = _format_num(prod.get("min_qty", 0.0))
        ub = _format_num(prod["max_qty"]) if prod.get("max_qty") is not None else "None"
        lines.append(
            f'{vname} = pulp.LpVariable("{vname}", lowBound={lb}, upBound={ub}, cat="{cat}")'
        )

    lines.append("")
    lines.append("# Objective function: Maximize Total Profit")
    obj_terms = [f'{_format_num(prod["profit"])} * {vn}' for prod, vn in zip(products, var_names)]
    lines.append(f'prob += {" + ".join(obj_terms)}, "Total_Profit"')

    lines.append("")
    lines.append("# Resource constraints (Machine, Labor, etc.)")
    for idx, c in enumerate(constraints):
        terms = []
        for coeff, vn in zip(c["coefficients"], var_names):
            c_val = float(coeff)
            if abs(c_val) > 1e-12:
                terms.append(f"{_format_num(c_val)} * {vn}")
        lhs = " + ".join(terms) if terms else "0"
        sense = c["sense"]
        op = "==" if sense == "=" else sense
        cname = _safe_name(c["name"], f"Constraint_{idx + 1}")
        lines.append(f'prob += {lhs} {op} {_format_num(c["rhs"])}, "{cname}"')

    lines.extend(
        [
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
            f'print(f"\\nMaximum Profit (Objective Value): {currency}{{pulp.value(prob.objective):,.2f}}")',
            "",
            'print("\\nConstraint Summary:")',
            "for name, constraint in prob.constraints.items():",
            "    rhs = -constraint.constant",
            "    lhs = rhs + constraint.slack if constraint.sense == -1 else rhs - constraint.slack",
            '    slack = 0.0 if abs(constraint.slack) < 1e-9 else constraint.slack',
            '    print(f"  {name}: Used={lhs:.2f}, Limit={rhs:.2f}, Slack={slack:.2f}")',
        ]
    )
    return "\n".join(lines)


def solve_production_lp(
    products: list[dict[str, Any]],
    constraints: list[dict[str, Any]],
    problem_name: str = "Production_Planning_Profit_Maximization",
    variable_type: str = "Continuous",
    currency: str = "$",
) -> dict[str, Any]:
    """Solve a profit-maximization production planning LP using PuLP.

    Args:
        products: List of dicts with keys `name`, `profit`, optional `min_qty`, `max_qty`, `symbol`.
        constraints: List of dicts with keys `name`, `coefficients`, `sense` ('<=', '>=', '='), `rhs`, optional `unit`.
        problem_name: Name of the PuLP problem.
        variable_type: 'Continuous' or 'Integer'.
        currency: Currency symbol for formatted console output.

    Returns:
        Structured dictionary with status, optimal decision variables, objective value,
        constraint usage/slack/shadow prices, corner-point analysis (for 2 vars),
        console output text, and runnable PuLP Python code.
    """
    if not products or len(products) < 1:
        return {"status": "error", "error": "Please provide at least one product (decision variable)."}
    if len(products) > 12:
        return {"status": "error", "error": "Maximum 12 products are supported in the interactive planner."}
    if not constraints or len(constraints) < 1:
        return {"status": "error", "error": "Please provide at least one constraint."}
    if len(constraints) > 20:
        return {"status": "error", "error": "Maximum 20 constraints are supported in the interactive planner."}

    normalized_products: list[dict[str, Any]] = []
    used_var_names: set[str] = set()
    for i, p in enumerate(products):
        raw_name = str(p.get("name", f"Product_{i + 1}")).strip() or f"Product_{i + 1}"
        profit = float(p.get("profit", 0.0))
        min_qty = float(p.get("min_qty", 0.0) if p.get("min_qty") is not None else 0.0)
        max_qty_raw = p.get("max_qty")
        max_qty = None if max_qty_raw in (None, "") else float(max_qty_raw)
        if min_qty < 0:
            return {"status": "error", "error": f"Minimum quantity for '{raw_name}' cannot be negative."}
        if max_qty is not None and max_qty < min_qty:
            return {
                "status": "error",
                "error": f"Maximum quantity for '{raw_name}' must be >= minimum quantity ({min_qty}).",
            }
        safe_var = _safe_name(raw_name, f"x{i + 1}")
        if safe_var in used_var_names:
            safe_var = f"{safe_var}_{i + 1}"
        used_var_names.add(safe_var)
        normalized_products.append(
            {
                "name": raw_name,
                "var_name": safe_var,
                "symbol": str(p.get("symbol") or f"x{i + 1}"),
                "profit": profit,
                "min_qty": min_qty,
                "max_qty": max_qty,
            }
        )

    valid_senses = {"<=", ">=", "="}
    normalized_constraints: list[dict[str, Any]] = []
    used_c_names: set[str] = set()
    for j, c in enumerate(constraints):
        raw_cname = str(c.get("name", f"Constraint_{j + 1}")).strip() or f"Constraint_{j + 1}"
        coeffs = c.get("coefficients", [])
        if len(coeffs) != len(normalized_products):
            return {
                "status": "error",
                "error": (
                    f"Constraint '{raw_cname}' has {len(coeffs)} coefficients, "
                    f"expected {len(normalized_products)} (one per product)."
                ),
            }
        sense = str(c.get("sense", "<=")).strip()
        if sense == "==":
            sense = "="
        if sense not in valid_senses:
            return {
                "status": "error",
                "error": f"Constraint '{raw_cname}' has invalid sense '{sense}'. Use '<=', '>=', or '='.",
            }
        rhs = float(c.get("rhs", 0.0))
        safe_cname = _safe_name(raw_cname, f"C_{j + 1}")
        if safe_cname in used_c_names:
            safe_cname = f"{safe_cname}_{j + 1}"
        used_c_names.add(safe_cname)
        normalized_constraints.append(
            {
                "name": raw_cname,
                "safe_name": safe_cname,
                "coefficients": [float(v) for v in coeffs],
                "sense": sense,
                "rhs": rhs,
                "unit": str(c.get("unit", "")).strip(),
            }
        )

    cat = pulp.LpInteger if str(variable_type).lower() == "integer" else pulp.LpContinuous
    cat_label = "Integer" if cat == pulp.LpInteger else "Continuous"

    prob = pulp.LpProblem(_safe_name(problem_name, "Production_Planning"), pulp.LpMaximize)

    lp_vars: list[pulp.LpVariable] = []
    for p in normalized_products:
        lp_vars.append(
            pulp.LpVariable(
                p["var_name"],
                lowBound=p["min_qty"],
                upBound=p["max_qty"],
                cat=cat,
            )
        )

    # Objective function
    prob += pulp.lpSum(p["profit"] * v for p, v in zip(normalized_products, lp_vars)), "Total_Profit"

    # Constraints
    lp_constraints: list[pulp.LpConstraint] = []
    for c in normalized_constraints:
        expr = pulp.lpSum(coeff * v for coeff, v in zip(c["coefficients"], lp_vars))
        if c["sense"] == "<=":
            constraint_obj = expr <= c["rhs"]
        elif c["sense"] == ">=":
            constraint_obj = expr >= c["rhs"]
        else:
            constraint_obj = expr == c["rhs"]
        prob += constraint_obj, c["safe_name"]
        lp_constraints.append(prob.constraints[c["safe_name"]])

    solver = pulp.PULP_CBC_CMD(msg=False)
    status_code = prob.solve(solver)
    status_text = pulp.LpStatus.get(status_code, "Unknown")
    is_optimal = status_text == "Optimal"

    decision_variables: list[dict[str, Any]] = []
    obj_value: float | None = None

    if is_optimal:
        obj_value = float(pulp.value(prob.objective) or 0.0)
        for p, v in zip(normalized_products, lp_vars):
            val = float(v.varValue or 0.0)
            contrib = val * p["profit"]
            share = (contrib / obj_value * 100.0) if obj_value and abs(obj_value) > 1e-9 else 0.0
            reduced_cost = getattr(v, "dj", None)
            decision_variables.append(
                {
                    "name": p["name"],
                    "var_name": p["var_name"],
                    "symbol": p["symbol"],
                    "profit_per_unit": round(p["profit"], 4),
                    "optimal_value": round(val, 4),
                    "profit_contribution": round(contrib, 4),
                    "profit_share_pct": round(share, 2),
                    "reduced_cost": (
                        round(float(reduced_cost), 4)
                        if (cat == pulp.LpContinuous and reduced_cost is not None)
                        else None
                    ),
                    "min_qty": p["min_qty"],
                    "max_qty": p["max_qty"],
                }
            )
    else:
        for p in normalized_products:
            decision_variables.append(
                {
                    "name": p["name"],
                    "var_name": p["var_name"],
                    "symbol": p["symbol"],
                    "profit_per_unit": round(p["profit"], 4),
                    "optimal_value": None,
                    "profit_contribution": None,
                    "profit_share_pct": 0.0,
                    "reduced_cost": None,
                    "min_qty": p["min_qty"],
                    "max_qty": p["max_qty"],
                }
            )

    constraint_results: list[dict[str, Any]] = []
    for c, lp_c in zip(normalized_constraints, lp_constraints):
        if is_optimal:
            used = sum(coeff * float(v.varValue or 0.0) for coeff, v in zip(c["coefficients"], lp_vars))
            if c["sense"] == "<=":
                slack = c["rhs"] - used
            elif c["sense"] == ">=":
                slack = used - c["rhs"]
            else:
                slack = abs(c["rhs"] - used)
            is_binding = abs(slack) < 1e-4
            utilization = (used / c["rhs"] * 100.0) if abs(c["rhs"]) > 1e-9 else (100.0 if is_binding else 0.0)
            shadow = getattr(lp_c, "pi", None)
            shadow_val = (
                round(float(shadow), 4) if (cat == pulp.LpContinuous and shadow is not None) else None
            )
        else:
            used = None
            slack = None
            is_binding = False
            utilization = None
            shadow_val = None

        constraint_results.append(
            {
                "name": c["name"],
                "safe_name": c["safe_name"],
                "coefficients": c["coefficients"],
                "sense": c["sense"],
                "rhs": c["rhs"],
                "unit": c["unit"],
                "used": round(used, 4) if used is not None else None,
                "slack": round(slack, 4) if slack is not None else None,
                "is_binding": is_binding,
                "utilization_pct": round(utilization, 2) if utilization is not None else None,
                "shadow_price": shadow_val,
            }
        )

    optimal_pt = (
        (float(lp_vars[0].varValue or 0.0), float(lp_vars[1].varValue or 0.0))
        if (is_optimal and len(lp_vars) == 2)
        else None
    )
    geometry_2d = _compute_2d_feasible_region(normalized_products, normalized_constraints, optimal_pt)

    # Objective expression text
    obj_formula = " + ".join(
        f"{_format_num(p['profit'])}{p['symbol']}" for p in normalized_products
    )
    constraint_formulas = []
    for c in normalized_constraints:
        lhs = " + ".join(
            f"{_format_num(coeff)}{p['symbol']}"
            for coeff, p in zip(c["coefficients"], normalized_products)
            if abs(coeff) > 1e-12
        ) or "0"
        symbol = "≤" if c["sense"] == "<=" else ("≥" if c["sense"] == ">=" else "=")
        unit_suffix = f" {c['unit']}" if c["unit"] else ""
        constraint_formulas.append(f"{lhs} {symbol} {_format_num(c['rhs'])}{unit_suffix}  ({c['name']})")

    # Build authentic console printout matching Practical 3 requirement
    console_lines = [
        "=" * 58,
        f"  Practical 3: PuLP Production Planning Optimization",
        f"  Solver: PULP_CBC_CMD  |  PuLP v{pulp.__version__}",
        "=" * 58,
        f"Status: {status_text}",
        f"Variable Type: {cat_label}",
        "",
        f"Objective: Maximize Z = {obj_formula}",
    ]
    if is_optimal and obj_value is not None:
        console_lines.append("")
        console_lines.append("Optimal Decision Variable Values:")
        for dv in decision_variables:
            label = (
                f"{dv['name']} ({dv['symbol']})"
                if dv["var_name"] == dv["name"]
                else f"{dv['name']} ({dv['var_name']})"
            )
            console_lines.append(
                f"  {label} = {_format_num(dv['optimal_value'], 4)} units"
                f"   [Profit contribution: {currency}{dv['profit_contribution']:,.2f}]"
            )
        console_lines.append("")
        console_lines.append(f"Optimal Objective Value (Maximum Profit): {currency}{obj_value:,.2f}")
        console_lines.append("")
        console_lines.append("Constraint Usage & Slack:")
        for cr in constraint_results:
            state = "BINDING" if cr["is_binding"] else "SLACK"
            sp_text = f" | Shadow Price: {currency}{cr['shadow_price']:.2f}" if cr["shadow_price"] is not None else ""
            unit = f" {cr['unit']}" if cr["unit"] else ""
            console_lines.append(
                f"  {cr['name']}: {_format_num(cr['used'], 2)} / {_format_num(cr['rhs'], 2)}{unit} "
                f"(Slack: {_format_num(cr['slack'], 2)}) [{state}]{sp_text}"
            )
    else:
        console_lines.append("")
        console_lines.append(f"No optimal solution found (Status: {status_text}).")
        if status_text == "Infeasible":
            console_lines.append("Hint: Check conflicting >= / <= constraints or tight capacity limits.")
        elif status_text == "Unbounded":
            console_lines.append("Hint: Add upper capacity constraints to bound the profit.")

    console_output = "\n".join(console_lines)
    python_code = generate_pulp_code(
        problem_name=problem_name,
        products=normalized_products,
        constraints=normalized_constraints,
        variable_type=cat_label,
        currency=currency,
    )

    return {
        "status": "success",
        "solver_status": status_text,
        "is_optimal": is_optimal,
        "pulp_version": pulp.__version__,
        "problem_name": problem_name,
        "variable_type": cat_label,
        "currency": currency,
        "objective_value": round(obj_value, 4) if obj_value is not None else None,
        "objective_formula": f"Maximize Z = {obj_formula}",
        "constraint_formulas": constraint_formulas,
        "decision_variables": decision_variables,
        "constraints": constraint_results,
        "geometry_2d": geometry_2d,
        "console_output": console_output,
        "python_code": python_code,
    }
