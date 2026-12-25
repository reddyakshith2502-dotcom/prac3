# Production Planning Agent
# Requires:  pip install "pulp<4"
# Loop: read a command (perceive) -> update the problem (decide) -> solve and report (act)

from __future__ import annotations

import io
from contextlib import redirect_stdout
from typing import Any

from pulp import PULP_CBC_CMD, LpMaximize, LpProblem, LpStatus, LpVariable, value


class ProductionAgent:
    def __init__(self) -> None:
        self.data = {"profit_a": 40, "profit_b": 30, "machine": 100, "labor": 80}

    def solve(self):
        d = self.data
        model = LpProblem("Production", LpMaximize)
        a = LpVariable("A", lowBound=0)
        b = LpVariable("B", lowBound=0)
        model += d["profit_a"] * a + d["profit_b"] * b
        model += 2 * a + b <= d["machine"], "Machine"
        model += a + 2 * b <= d["labor"], "Labor"
        model.solve(PULP_CBC_CMD(msg=False))
        return model, a.varValue, b.varValue

    def report(self) -> None:
        model, a, b = self.solve()
        if LpStatus[model.status] != "Optimal":
            print("No optimal solution found:", LpStatus[model.status])
            return
        print(f"\nProduce A = {a:g}, B = {b:g}")
        print(f"Maximum profit = {value(model.objective):g}")
        print(f"Machine hours used = {2 * a + b:g} of {self.data['machine']:g}")
        print(f"Labor hours used = {a + 2 * b:g} of {self.data['labor']:g}")
        for name, c in model.constraints.items():
            if c.pi > 0:
                print(f"Advice: one more {name.lower()} hour adds about {c.pi:.2f} profit.")

    def act(self, command: str) -> None:
        parts = command.lower().split()
        if parts == ["solve"]:
            self.report()
        elif len(parts) == 3 and parts[0] == "set" and parts[1] in self.data:
            try:
                number = float(parts[2])
            except ValueError:
                print("The value must be a number.")
                return
            if not 0 <= number < float("inf"):
                print("The value must be zero or more.")
                return
            self.data[parts[1]] = number
            self.report()
        else:
            print("Commands: solve | set <profit_a|profit_b|machine|labor> <number> | exit")

    def execute_for_api(self, command: str) -> dict[str, Any]:
        """Run a single Perceive->Decide->Act command and capture exact printed output."""
        buf = io.StringIO()
        with redirect_stdout(buf):
            if command.strip().lower() == "exit":
                print("Session reset requested. Type 'solve' or 'set machine 120' to continue.")
            else:
                self.act(command)

        output = buf.getvalue().strip()
        model, a, b = self.solve()
        status = LpStatus[model.status]
        advice = [
            f"One more {name.lower()} hour adds about {c.pi:.2f} profit."
            for name, c in model.constraints.items()
            if status == "Optimal" and c.pi is not None and c.pi > 0
        ]
        return {
            "status": "success",
            "command": command.strip(),
            "output": output,
            "data": dict(self.data),
            "solver_status": status,
            "a": round(float(a or 0.0), 4) if status == "Optimal" else None,
            "b": round(float(b or 0.0), 4) if status == "Optimal" else None,
            "objective": round(float(value(model.objective) or 0.0), 4) if status == "Optimal" else None,
            "advice": advice,
        }

    def run(self) -> None:
        print("Production Planning Agent. Type 'solve', 'set machine 120' or 'exit'.")
        while True:
            try:
                command = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if command.lower() == "exit":
                break
            self.act(command)


if __name__ == "__main__":
    ProductionAgent().run()
