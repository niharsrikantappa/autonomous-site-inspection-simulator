import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fleet_sim.v5.rollouts_v57 import BEHAVIORS_V57, CONTINUATIONS_V57, make_jobs_v57
from fleet_sim.v5.training_v57 import relabel_rows
from fleet_sim.v5.v57 import LearnedControllerV57, kpi_gate_table
from run_v57 import load_config, make_jobs


class V57Tests(unittest.TestCase):
    def test_closed_loop_behavior_mixture(self):
        self.assertEqual(BEHAVIORS_V57.count("learned_v55"), 6)
        self.assertEqual(BEHAVIORS_V57.count("learned_v54"), 2)
        self.assertEqual(BEHAVIORS_V57.count("exploratory_v55"), 2)
        self.assertAlmostEqual(sum(w for _, w in CONTINUATIONS_V57), 1.0)

    def test_dataset_jobs_environment_disjoint(self):
        config = {"dataset_v57": {
            "missions_by_split": {"train": 6, "validation": 3,
                                  "test": 3, "ood": 3},
            "mission": {"max_decisions": 3}}}
        jobs = make_jobs_v57(config)
        seeds = {}
        for job in jobs:
            seeds.setdefault(job["split"], set()).add(job["seed"])
        splits = list(seeds.values())
        for i, left in enumerate(splits):
            for right in splits[i + 1:]:
                self.assertFalse(left & right)

    def test_relabel_deltas(self):
        rows = [{"rollout_return": 10.0, "distance_traveled_m": 100.0,
                 "deferral_delta": 2, "waiting_time_min": 2.0,
                 "priority_weighted_inspection_delta": 1.5,
                 "coverage_delta_m2": 50.0}]
        out = relabel_rows(rows, distance_extra=0.01, deferral_extra=0.5,
                           wait_extra=0.25, inspection_extra=0.5,
                           coverage_extra=0.002)
        self.assertAlmostEqual(out[0]["rollout_return"], 8.35)
        self.assertEqual(rows[0]["rollout_return"], 10.0)

    def test_kpi_gate_table(self):
        agg = {"collisions": 0.0, "near_misses": 1.0, "utility": 151.0,
               "distance_m": 445.0, "yield_wait_min": 21.0,
               "coverage_final": 0.885, "checkpoints_inspected": 15.2,
               "checkpoint_deferrals": 3.0}
        table = kpi_gate_table(agg)
        self.assertTrue(table["all_gates_pass"])
        self.assertTrue(table["all_stretch_pass"])
        self.assertEqual(table["gates_passed"], 8)

    def test_confirmation_seeds_disjoint_from_validation_and_fresh(self):
        config = load_config(
            Path(__file__).resolve().parents[1] / "configs/v5_7.yaml")
        validation = {j["seed"] for j in make_jobs(
            config, "checkpoint.pt", "validation-closed_last",
            policies=("learned_v57",))}
        confirmation = {j["seed"] for j in make_jobs(
            config, "checkpoint.pt", "confirmation-closed_last",
            policies=("learned_v57",))}
        fresh = {j["seed"] for j in make_jobs(
            config, "checkpoint.pt", "final", policies=("learned_v57",))
            if j["suite"].startswith("fresh57")}
        self.assertFalse(validation & confirmation)
        self.assertFalse(confirmation & fresh)
        self.assertEqual(len(confirmation), 18)

    def test_physical_safety_parameters_match_champion(self):
        controller = LearnedControllerV57.__new__(LearnedControllerV57)
        policy = controller._physical_policy()
        self.assertEqual(policy.speed_factor, 0.94)
        self.assertEqual(policy.yield_distance_m, 1.55)
        self.assertEqual(policy.desired_human_distance_m, 1.30)
        self.assertEqual(policy.dynamic_inflation_cells, 2)


if __name__ == "__main__":
    unittest.main()
