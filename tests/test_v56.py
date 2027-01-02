import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fleet_sim.v5.training_v56 import relabel_rows
from fleet_sim.v5.v56 import LearnedControllerV56, kpi_gate_table


class V56Tests(unittest.TestCase):
    def test_relabel_penalizes_wait_and_rewards_inspection(self):
        rows = [{"rollout_return": 10.0, "distance_traveled_m": 100.0,
                 "deferral_delta": 2, "waiting_time_min": 2.0,
                 "priority_weighted_inspection_delta": 1.5,
                 "coverage_delta_m2": 50.0}]
        out = relabel_rows(rows, distance_extra=0.015, deferral_extra=0.75,
                           wait_extra=0.60, inspection_extra=0.75,
                           coverage_extra=0.004)
        expected = 10.0 - 1.5 - 1.5 - 1.2 + 1.125 + 0.2
        self.assertAlmostEqual(out[0]["rollout_return"], expected)
        self.assertEqual(rows[0]["rollout_return"], 10.0)

    def test_kpi_gate_table(self):
        agg = {"collisions": 0.0, "near_misses": 1.0, "utility": 151.0,
               "distance_m": 445.0, "yield_wait_min": 21.0,
               "coverage_final": 0.885, "checkpoints_inspected": 15.2,
               "checkpoint_deferrals": 3.0}
        table = kpi_gate_table(agg)
        self.assertTrue(table["all_gates_pass"])
        self.assertTrue(table["all_stretch_pass"])
        agg["yield_wait_min"] = 24.5
        table = kpi_gate_table(agg)
        self.assertFalse(table["all_gates_pass"])
        self.assertFalse(table["gates"]["yield_wait_min"]["pass"])

    def test_physical_safety_parameters_match_champion(self):
        controller = LearnedControllerV56.__new__(LearnedControllerV56)
        policy = controller._physical_policy()
        self.assertEqual(policy.speed_factor, 0.94)
        self.assertEqual(policy.yield_distance_m, 1.55)
        self.assertEqual(policy.desired_human_distance_m, 1.30)
        self.assertEqual(policy.dynamic_inflation_cells, 2)


if __name__ == "__main__":
    unittest.main()
