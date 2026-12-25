"""Google ADK agent definition for PuLP Linear Programming production planning."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents.llm_agent import Agent

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

load_dotenv(_PROJECT_ROOT / ".env", override=False)

from lp_solver import solve_production_lp  # noqa: E402

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def run_pulp_production_model(
    products_json: str,
    constraints_json: str,
    problem_name: str = "Production_Planning",
    variable_type: str = "Continuous",
    currency: str = "$",
) -> dict:
    """Solve a profit-maximization production planning LP using PuLP.

    Args:
        products_json: JSON array of objects, each with `name`, `profit`, optional `min_qty`, `max_qty`.
        constraints_json: JSON array of objects, each with `name`, `coefficients` (list matching product order), `sense` ('<=', '>=', '='), `rhs`, optional `unit`.
        problem_name: Descriptive problem name.
        variable_type: 'Continuous' or 'Integer'.
        currency: Currency symbol such as '$' or '₹'.

    Returns:
        Dictionary containing optimal decision variable values, objective value, slack, and shadow prices.
    """
    try:
        products = json.loads(products_json)
        constraints = json.loads(constraints_json)
    except json.JSONDecodeError as exc:
        return {"status": "error", "error": f"Invalid JSON input: {exc}"}

    return solve_production_lp(
        products=products,
        constraints=constraints,
        problem_name=problem_name,
        variable_type=variable_type,
        currency=currency,
    )


AGENT_INSTRUCTION = """You are an Operations Research & Linear Programming Optimization Agent for Practical 3 (Production Planning using PuLP).

Rules:
1. ALWAYS call `run_pulp_production_model` whenever solving or modifying a production planning problem — NEVER guess or calculate optimal values in your head.
2. When presenting results, clearly include:
   - **Solver Status** (Optimal / Infeasible / Unbounded)
   - **Optimal Decision Variable Values** (exact quantities per product)
   - **Optimal Objective Value** (maximum total profit)
   - **Constraint Analysis** (used vs. limit, slack, binding status, and shadow prices when available)
   - **Actionable Recommendation** (which bottleneck resource to expand first for the highest marginal profit)
3. Keep explanations crisp, accurate, and easy to follow for students and plant managers.
"""

root_agent = Agent(
    name="pulp_production_planning_agent",
    model=DEFAULT_MODEL,
    description=(
        "Formulates and solves profit-maximization production planning linear programs "
        "using PuLP with machine, labor, and custom resource constraints."
    ),
    instruction=AGENT_INSTRUCTION,
    tools=[run_pulp_production_model],
)
