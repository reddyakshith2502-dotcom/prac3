"""FastAPI web server for Practical 3: PuLP Production Planning Studio + Google Gemini API."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

load_dotenv(BASE_DIR / ".env", override=False)

from lp_solver import PRESET_SCENARIOS, solve_production_lp  # noqa: E402
from production_agent import ProductionAgent  # noqa: E402

_agent_sessions: dict[str, ProductionAgent] = {}

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
SUGGESTED_MODELS = [
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]

app = FastAPI(
    title="Practical 3: PuLP Production Planning Optimizer",
    description=(
        "Interactive Linear Programming studio powered by PuLP (CBC solver) "
        "and Google Gemini API for natural-language formulation and optimization advice."
    ),
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _resolve_api_key(user_key: str | None) -> str:
    candidate = (user_key or "").strip()
    if candidate:
        return candidate
    env_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if env_key and env_key != "your_google_api_key_here":
        return env_key
    return ""


def _has_env_api_key() -> bool:
    return bool(_resolve_api_key(None))


def _resolve_model(model: str | None) -> str:
    cleaned = (model or "").strip()
    return cleaned or DEFAULT_MODEL


def _get_genai_client(api_key: str):
    from google import genai

    return genai.Client(api_key=api_key)


def _extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from Gemini output."""
    raw = text.strip()
    # Strip markdown fences if present
    fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", raw, flags=re.IGNORECASE)
    if fenced:
        raw = fenced.group(1)
    else:
        first = raw.find("{")
        last = raw.rfind("}")
        if first != -1 and last != -1 and last > first:
            raw = raw[first : last + 1]
    return json.loads(raw)


def _friendly_genai_error(exc: Exception) -> str:
    msg = str(exc)
    lower = msg.lower()
    if "api_key" in lower or "api key" in lower or "unauthenticated" in lower or "401" in lower:
        return f"Invalid or unauthorized Google API key. Check your key at https://aistudio.google.com/app/apikey. Details: {msg}"
    if "not found" in lower or "404" in lower:
        return f"Selected Gemini model was not found for this API key. Try switching the model selector (e.g., gemini-2.5-flash). Details: {msg}"
    if "quota" in lower or "429" in lower or "rate" in lower:
        return f"Google API quota or rate limit exceeded. Wait a moment or try another Flash model. Details: {msg}"
    return f"Google Gemini API call failed: {msg}"


# --- Request models ---


class ProductInput(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    symbol: str | None = None
    profit: float
    min_qty: float = Field(default=0.0, ge=0.0)
    max_qty: float | None = None


class ConstraintInput(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    coefficients: list[float]
    sense: str = Field(default="<=")
    rhs: float
    unit: str = ""


class SolveRequest(BaseModel):
    problem_name: str = Field(default="Production_Planning_Profit_Maximization")
    variable_type: str = Field(default="Continuous")
    currency: str = Field(default="$", max_length=6)
    products: list[ProductInput]
    constraints: list[ConstraintInput]


class AgentCommandRequest(BaseModel):
    command: str = Field(..., min_length=1, max_length=200)
    data: dict[str, float] | None = None


class VerifyKeyRequest(BaseModel):
    api_key: str = Field(..., min_length=1)
    model: str | None = None


class NaturalLanguageLPRequest(BaseModel):
    prompt: str = Field(..., min_length=5, max_length=5000)
    api_key: str | None = None
    model: str | None = None


class AnalyzeRequest(BaseModel):
    problem: SolveRequest
    question: str | None = None
    api_key: str | None = None
    model: str | None = None


class ChatMessage(BaseModel):
    role: str
    text: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    current_problem: SolveRequest | None = None
    history: list[ChatMessage] = Field(default_factory=list)
    api_key: str | None = None
    model: str | None = None


# --- Core Endpoints ---


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "default_model": DEFAULT_MODEL,
        "suggested_models": SUGGESTED_MODELS,
        "env_api_key_configured": _has_env_api_key(),
    }


@app.get("/api/presets")
async def get_presets() -> dict[str, Any]:
    return {
        "status": "success",
        "default_preset": "classic_furniture",
        "presets": list(PRESET_SCENARIOS.values()),
    }


@app.post("/api/solve")
async def api_solve(req: SolveRequest) -> dict[str, Any]:
    result = solve_production_lp(
        products=[p.model_dump() for p in req.products],
        constraints=[c.model_dump() for c in req.constraints],
        problem_name=req.problem_name,
        variable_type=req.variable_type,
        currency=req.currency or "$",
    )
    if result.get("status") != "success":
        raise HTTPException(status_code=400, detail=result.get("error", "Solver error"))
    return result


@app.post("/api/agent/command")
async def api_agent_command(req: AgentCommandRequest) -> dict[str, Any]:
    """Run a Perceive -> Decide -> Act command on the user's exact ProductionAgent class."""
    agent = ProductionAgent()
    if req.data:
        for key in ("profit_a", "profit_b", "machine", "labor"):
            if key in req.data:
                try:
                    val = float(req.data[key])
                    if 0 <= val < float("inf"):
                        agent.data[key] = val
                except (TypeError, ValueError):
                    pass
    return agent.execute_for_api(req.command)


# --- Google Gemini API Endpoints ---


@app.post("/api/verify-key")
async def api_verify_key(req: VerifyKeyRequest) -> dict[str, Any]:
    key = req.api_key.strip()
    model_name = _resolve_model(req.model)
    if not key:
        raise HTTPException(status_code=400, detail="Please enter a Google Gemini API key.")

    try:
        client = _get_genai_client(key)
        response = client.models.generate_content(
            model=model_name,
            contents="Reply with the single word: READY",
        )
        reply_text = (getattr(response, "text", None) or "READY").strip()
        return {
            "status": "success",
            "valid": True,
            "model": model_name,
            "message": f"Connected to Google Gemini ({model_name}). Response: {reply_text[:40]}",
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=_friendly_genai_error(exc)) from exc


@app.post("/api/ai/formulate")
async def api_ai_formulate(req: NaturalLanguageLPRequest) -> dict[str, Any]:
    """Use Google Gemini to formulate a natural-language LP problem, then solve with PuLP."""
    api_key = _resolve_api_key(req.api_key)
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="Missing Google API key. Paste your Gemini API key in the API Key box and click Connect.",
        )
    model_name = _resolve_model(req.model)

    system_prompt = """You are an expert Operations Research assistant.
Convert the user's production planning problem description into a valid JSON linear program schema.
Return ONLY a single JSON object (no extra commentary outside JSON) with this exact structure:
{
  "problem_name": "Short_Snake_Case_Name",
  "currency": "$",
  "variable_type": "Continuous",
  "products": [
    {"name": "Chairs", "symbol": "x1", "profit": 40, "min_qty": 0, "max_qty": null}
  ],
  "constraints": [
    {"name": "Machine Hours", "coefficients": [2, 1], "sense": "<=", "rhs": 100, "unit": "hrs"}
  ],
  "summary": "Brief 1-sentence summary of the formulated model."
}
Rules:
- `products` must contain 1 to 12 products with numeric `profit`.
- `variable_type` must be "Continuous" or "Integer" (use "Integer" only if explicitly requested or whole units required).
- `constraints` must have `coefficients` length EXACTLY equal to `products` length, in the same order.
- `sense` must be "<=", ">=", or "=".
- Use currency "₹" if the prompt mentions rupees/INR/Rs, "€" for euro, "£" for pound, else "$".
- If a product has a max demand/limit like "at most 30", put it in `max_qty`. If it has a min order like "at least 10", put it in `min_qty`.
"""
    try:
        from google.genai import types

        client = _get_genai_client(api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=f"Problem statement:\n{req.prompt.strip()}",
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise ValueError("Gemini returned an empty response.")
        spec = _extract_json_object(raw_text)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=_friendly_genai_error(exc)) from exc

    products = spec.get("products") or []
    constraints = spec.get("constraints") or []
    problem_name = str(spec.get("problem_name") or "AI_Production_Plan")
    variable_type = str(spec.get("variable_type") or "Continuous")
    currency = str(spec.get("currency") or "$")[:6]

    lp_result = solve_production_lp(
        products=products,
        constraints=constraints,
        problem_name=problem_name,
        variable_type=variable_type,
        currency=currency,
    )
    if lp_result.get("status") != "success":
        raise HTTPException(
            status_code=400,
            detail=f"Gemini formulated a model, but PuLP rejected it: {lp_result.get('error')}",
        )

    # Also get a crisp executive explanation of the PuLP optimal result
    explanation = spec.get("summary") or ""
    try:
        explain_resp = client.models.generate_content(
            model=model_name,
            contents=(
                "Explain this exact PuLP optimization output in 3-5 clear bullet points for a student/manager. "
                "Highlight optimal decision variables, maximum profit, binding vs slack constraints, and the best "
                "resource to expand first based on shadow prices.\n\n"
                f"{lp_result['console_output']}"
            ),
        )
        ai_text = (getattr(explain_resp, "text", None) or "").strip()
        if ai_text:
            explanation = ai_text
    except Exception:
        # Keep short summary if secondary call fails
        pass

    return {
        "status": "success",
        "model": model_name,
        "formulated_problem": {
            "problem_name": problem_name,
            "variable_type": "Integer" if variable_type.lower() == "integer" else "Continuous",
            "currency": currency,
            "products": products,
            "constraints": constraints,
        },
        "solution": lp_result,
        "explanation": explanation,
    }


@app.post("/api/ai/analyze")
async def api_ai_analyze(req: AnalyzeRequest) -> dict[str, Any]:
    """Run PuLP on the active problem and ask Google Gemini for a deep managerial & math explanation."""
    api_key = _resolve_api_key(req.api_key)
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="Missing Google API key. Paste your Gemini API key in the API Key box and click Connect.",
        )
    model_name = _resolve_model(req.model)

    lp_result = solve_production_lp(
        products=[p.model_dump() for p in req.problem.products],
        constraints=[c.model_dump() for c in req.problem.constraints],
        problem_name=req.problem.problem_name,
        variable_type=req.problem.variable_type,
        currency=req.problem.currency or "$",
    )
    if lp_result.get("status") != "success":
        raise HTTPException(status_code=400, detail=lp_result.get("error", "Solver error"))

    user_q = (req.question or "").strip() or (
        "Provide a complete Practical 3 analysis of this PuLP linear programming solution: "
        "1) Verify the optimal decision variables and maximum profit, "
        "2) Identify binding vs non-binding constraints and interpret slack, "
        "3) Explain shadow prices / marginal profit of adding 1 more unit of each resource, "
        "4) Recommend the #1 actionable decision for management."
    )

    try:
        client = _get_genai_client(api_key)
        prompt = (
            "You are a senior Operations Research tutor analyzing an exact PuLP CBC solver result.\n"
            "Do NOT invent numbers — cite ONLY the exact numbers below.\n\n"
            f"Formulation:\nObjective: {lp_result['objective_formula']}\n"
            + "\n".join(f"  - {cf}" for cf in lp_result["constraint_formulas"])
            + f"\n\nPuLP Console Output:\n{lp_result['console_output']}\n\n"
            f"User Request:\n{user_q}"
        )
        response = client.models.generate_content(model=model_name, contents=prompt)
        reply = (getattr(response, "text", None) or "").strip()
        if not reply:
            reply = "Gemini completed without returning text. Please try again."
    except Exception as exc:
        raise HTTPException(status_code=500, detail=_friendly_genai_error(exc)) from exc

    return {
        "status": "success",
        "model": model_name,
        "solution": lp_result,
        "analysis": reply,
    }


@app.post("/api/chat")
async def api_chat(req: ChatRequest) -> dict[str, Any]:
    """Conversational Gemini assistant grounded in the live PuLP model and tool calling."""
    api_key = _resolve_api_key(req.api_key)
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="Missing Google API key. Paste your Gemini API key in the API Key box and click Connect.",
        )
    model_name = _resolve_model(req.model)

    context_block = ""
    if req.current_problem is not None:
        live_sol = solve_production_lp(
            products=[p.model_dump() for p in req.current_problem.products],
            constraints=[c.model_dump() for c in req.current_problem.constraints],
            problem_name=req.current_problem.problem_name,
            variable_type=req.current_problem.variable_type,
            currency=req.current_problem.currency or "$",
        )
        if live_sol.get("status") == "success":
            context_block = (
                "\n\nCURRENT WORKSPACE MODEL (live from PuLP):\n"
                f"Objective: {live_sol['objective_formula']}\n"
                + "\n".join(f"  - {cf}" for cf in live_sol["constraint_formulas"])
                + f"\n\n{live_sol['console_output']}\n"
            )

    def solve_custom_lp(
        products_json: str,
        constraints_json: str,
        problem_name: str = "What_If_LP",
        variable_type: str = "Continuous",
        currency: str = "$",
    ) -> dict[str, Any]:
        """Solve a modified or new profit-maximization production planning LP with PuLP.

        Args:
            products_json: JSON string list of dicts with keys name, profit, optional min_qty, max_qty.
            constraints_json: JSON string list of dicts with keys name, coefficients (list of floats), sense ('<=','>=','='), rhs, optional unit.
            problem_name: Short name for the problem.
            variable_type: 'Continuous' or 'Integer'.
            currency: Currency symbol like '$' or '₹'.
        """
        try:
            products = json.loads(products_json)
            constraints = json.loads(constraints_json)
        except json.JSONDecodeError as exc:
            return {"status": "error", "error": f"Invalid JSON: {exc}"}
        res = solve_production_lp(
            products=products,
            constraints=constraints,
            problem_name=problem_name,
            variable_type=variable_type,
            currency=currency,
        )
        if res.get("status") == "success":
            return {
                "solver_status": res["solver_status"],
                "objective_value": res["objective_value"],
                "decision_variables": res["decision_variables"],
                "constraints": res["constraints"],
                "console_output": res["console_output"],
            }
        return res

    history_lines = []
    for msg in req.history[-8:]:
        label = "User" if msg.role == "user" else "Assistant"
        history_lines.append(f"{label}: {msg.text}")
    history_block = "\n".join(history_lines)

    system_instruction = (
        "You are an interactive Operations Research & PuLP Linear Programming AI tutor for Practical 3. "
        "Whenever a question asks to change coefficients, capacities, profits, or solve a new production "
        "planning scenario, ALWAYS call `solve_custom_lp` to compute the exact answer with PuLP — never do "
        "LP optimization in your head. Cite exact decision variable values, objective value, and slack."
        + context_block
    )

    try:
        from google.genai import types

        client = _get_genai_client(api_key)
        prompt = (
            (f"Recent conversation:\n{history_block}\n\n" if history_block else "")
            + f"User: {req.message.strip()}"
        )
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=[solve_custom_lp],
                temperature=0.2,
            ),
        )
        reply = (getattr(response, "text", None) or "").strip()
        if not reply:
            reply = "I ran the model, but didn't get a text summary back. Please rephrase your question."

        # Detect any tool calls recorded in automatic function calling history
        tool_calls: list[dict[str, Any]] = []
        afc = getattr(response, "automatic_function_calling_history", None) or []
        for entry in afc:
            parts = getattr(entry, "parts", None) or []
            for part in parts:
                fn_call = getattr(part, "function_call", None)
                if fn_call is not None:
                    tool_calls.append(
                        {
                            "name": getattr(fn_call, "name", "solve_custom_lp"),
                            "args": dict(getattr(fn_call, "args", {}) or {}),
                        }
                    )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=_friendly_genai_error(exc)) from exc

    return {
        "status": "success",
        "model": model_name,
        "reply": reply,
        "tool_calls": tool_calls,
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8001"))
    uvicorn.run(app, host="127.0.0.1", port=port, reload=False)
