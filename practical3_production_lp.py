"""
Practical 3: Linear Programming for Production Planning using PuLP.

Maximize total profit subject to machine hours and labor hours constraints.
Prints optimal decision variable values and objective value.

Run directly:
    python practical3_production_lp.py
"""

from lp_solver import PRESET_SCENARIOS, solve_production_lp


def main() -> None:
    preset = PRESET_SCENARIOS["classic_furniture"]
    result = solve_production_lp(
        products=preset["products"],
        constraints=preset["constraints"],
        problem_name=preset["problem_name"],
        variable_type=preset["variable_type"],
        currency=preset["currency"],
    )

    if result["status"] != "success":
        raise SystemExit(f"Solver error: {result['error']}")

    print(result["console_output"])


if __name__ == "__main__":
    main()
