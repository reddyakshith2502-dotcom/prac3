# Practical 3: Production Planning Optimization using PuLP & Google Gemini API

An interactive web studio and standalone Python script solving **linear programming (LP) production planning** problems with **PuLP** (CBC solver) to maximize profit subject to machine, labor, and custom resource constraints — with live **Google Gemini API** integration for natural-language problem formulation, optimization analysis, and what-if Q&A.

## Project Structure

```text
pulp_production_planner/
├── lp_solver.py                 # Deterministic PuLP LP/ILP solver, 2D feasible region math & codegen
├── practical3_production_lp.py  # Standalone Practical 3 CLI script (prints optimal vars & objective)
├── web_app.py                   # FastAPI server + Google Gemini API endpoints
├── lp_agent/
│   ├── __init__.py              # Exposes root_agent for Google ADK (`adk web` / `adk run`)
│   └── agent.py                 # ADK agent wired to PuLP solver tool
├── static/
│   ├── index.html               # Interactive studio UI
│   ├── styles.css               # Modern clean styling
│   └── app.js                   # Live solver UI, Feasible Region Canvas, Google API integration
├── test_lp_solver.py            # Unit tests for optimal values, shadow prices & edge cases
├── requirements.txt             # Dependencies (pulp, fastapi, uvicorn, google-genai, google-adk)
└── .env.example                 # Environment variable template
```

## Setup

```powershell
cd pulp_production_planner
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Running Practical 3

### Option A: Interactive Website (Recommended)
```powershell
.\.venv\Scripts\python.exe web_app.py
```
Open **http://127.0.0.1:8001** in your browser.

- The **PuLP LP solver**, **2D feasible region graph**, **corner-point table**, **what-if sliders**, **slack & shadow price bars**, **console printout**, and **auto-generated Python code** work immediately.
- **Google Gemini API Integration**: Paste your Google API key (from https://aistudio.google.com/app/apikey) into the top-right **API Key** box and click **Submit API Key** (session-only; never written to disk). You can then:
  - **Word Problem Solver**: Paste any plain-English production planning problem → Gemini formulates the LP → PuLP solves it and loads it straight into the interactive graph!
  - **Gemini AI Assistant**: Click **Analyze Current Solution** or ask what-if questions (e.g., *"What if Machine Hours increase by 20?"*) — Gemini calls the real Python PuLP tool to compute exact results.
- Alternatively, copy `.env.example` to `.env` and set `GOOGLE_API_KEY=...` so the server loads it automatically.

### Option B: Standalone CLI Script
```powershell
.\.venv\Scripts\python.exe practical3_production_lp.py
```

Default Practical 3 Problem:
- **Decision Variables**: Chairs (`x1`, \$40 profit/unit), Tables (`x2`, \$30 profit/unit)
- **Constraints**:
  - Machine Hours: `2x1 + x2 <= 100` hrs
  - Labor Hours: `x1 + 2x2 <= 80` hrs
- **Optimal Solution**: `Chairs = 40`, `Tables = 20`, **Maximum Profit = \$2,200.00**

### Option C: Google ADK Web UI
```powershell
.\.venv\Scripts\adk.exe web
```
Select `lp_agent` to chat with live tool-call traces.

## Running Unit Tests

```powershell
.\.venv\Scripts\python.exe -m unittest test_lp_solver.py -v
```
