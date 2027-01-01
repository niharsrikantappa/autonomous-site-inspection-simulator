import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fleet_sim.exploration import POLICIES, ExplorationConfig, ExplorationSimulator, generate_latent
from fleet_sim.layouts import get_layout
from fleet_sim.v5.training_v54 import relabel_rows
from fleet_sim.v5.v54 import LearnedControllerV54, candidate_actions_v54


class V54Tests(unittest.TestCase):
    def _sim(self, seed=123):
        config = ExplorationConfig(mission_minutes=30)
        latent = generate_latent("warehouse", seed, 30)
        sim = ExplorationSimulator(get_layout("warehouse"), latent,
                                   POLICIES["risk_adaptive"], config)
        sim.run_until(240)
        return sim

    def test_distance_aware_candidates_capped(self):
        sim = self._sim()
        actions, pruned = candidate_actions_v54(sim, 240)
        self.assertLessEqual(len(actions), 8)
        self.assertGreaterEqual(pruned, 0)
        self.assertTrue(any(a.target is not None for a in actions))

    def test_relabel_penalizes_distance_and_deferral(self):
        rows = [{"rollout_return": 10.0, "distance_traveled_m": 100.0,
                 "deferral_delta": 2, "waiting_time_min": 1.0}]
        out = relabel_rows(rows, distance_extra=0.03, deferral_extra=1.5,
                           wait_extra=0.0)
        self.assertAlmostEqual(out[0]["rollout_return"], 10.0 - 3.0 - 3.0)
        self.assertEqual(rows[0]["rollout_return"], 10.0)

    def test_physical_safety_parameters_match_champion(self):
        controller = LearnedControllerV54.__new__(LearnedControllerV54)
        policy = controller._physical_policy()
        self.assertEqual(policy.speed_factor, 0.94)
        self.assertEqual(policy.yield_distance_m, 1.55)
        self.assertEqual(policy.desired_human_distance_m, 1.30)
        self.assertEqual(policy.dynamic_inflation_cells, 2)


if __name__ == "__main__":
    unittest.main()
