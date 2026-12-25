"""Unit tests for Practical 3 PuLP Production Planning solver."""

from __future__ import annotations

import unittest

from lp_solver import PRESET_SCENARIOS, solve_production_lp


class TestProductionLP(unittest.TestCase):
    def test_classic_furniture_optimum(self) -> None:
        preset = PRESET_SCENARIOS["classic_furniture"]
        res = solve_production_lp(
            products=preset["products"],
            constraints=preset["constraints"],
            problem_name=preset["problem_name"],
            variable_type=preset["variable_type"],
        )
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["solver_status"], "Optimal")
        self.assertTrue(res["is_optimal"])
        # 2x + y <= 100, x + 2y <= 80, max 40x + 30y -> x=40, y=20, Z=2200
        self.assertAlmostEqual(res["objective_value"], 2200.0, places=3)
        vars_by_name = {v["name"]: v["optimal_value"] for v in res["decision_variables"]}
        self.assertAlmostEqual(vars_by_name["A"], 40.0, places=3)
        self.assertAlmostEqual(vars_by_name["B"], 20.0, places=3)
        # Shadow prices: Machine = 50/3 ≈ 16.6667, Labor = 20/3 ≈ 6.6667
        c_by_name = {c["name"]: c for c in res["constraints"]}
        self.assertTrue(c_by_name["Machine"]["is_binding"])
        self.assertTrue(c_by_name["Labor"]["is_binding"])
        self.assertAlmostEqual(c_by_name["Machine"]["shadow_price"], 50 / 3, places=3)
        self.assertAlmostEqual(c_by_name["Labor"]["shadow_price"], 20 / 3, places=3)
        self.assertIsNotNone(res["geometry_2d"])
        self.assertGreaterEqual(len(res["geometry_2d"]["corners"]), 4)

    def test_electronics_3var_integer(self) -> None:
        preset = PRESET_SCENARIOS["electronics_3var"]
        res = solve_production_lp(
            products=preset["products"],
            constraints=preset["constraints"],
            variable_type="Integer",
        )
        self.assertEqual(res["solver_status"], "Optimal")
        self.assertIsNone(res["geometry_2d"])
        for dv in res["decision_variables"]:
            self.assertAlmostEqual(dv["optimal_value"], round(dv["optimal_value"]), places=5)
        self.assertGreater(res["objective_value"], 0)

    def test_infeasible_detection(self) -> None:
        res = solve_production_lp(
            products=[{"name": "A", "profit": 10}, {"name": "B", "profit": 20}],
            constraints=[
                {"name": "Max Cap", "coefficients": [1, 1], "sense": "<=", "rhs": 10},
                {"name": "Min Demand", "coefficients": [1, 1], "sense": ">=", "rhs": 25},
            ],
        )
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["solver_status"], "Infeasible")
        self.assertFalse(res["is_optimal"])

    def test_validation_error_mismatched_coeffs(self) -> None:
        res = solve_production_lp(
            products=[{"name": "A", "profit": 10}, {"name": "B", "profit": 20}],
            constraints=[{"name": "Bad", "coefficients": [1], "sense": "<=", "rhs": 10}],
        )
        self.assertEqual(res["status"], "error")
        self.assertIn("coefficients", res["error"])

    def test_bakery_and_metal_presets(self) -> None:
        for key in ("bakery_demand", "metal_workshop"):
            preset = PRESET_SCENARIOS[key]
            res = solve_production_lp(
                products=preset["products"],
                constraints=preset["constraints"],
                variable_type=preset["variable_type"],
            )
            self.assertEqual(res["solver_status"], "Optimal", f"Preset {key} failed")
            self.assertGreater(res["objective_value"], 0)


if __name__ == "__main__":
    unittest.main()
