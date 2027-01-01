import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fleet_sim.exploration import POLICIES, ExplorationConfig, ExplorationSimulator, generate_latent
from fleet_sim.layouts import get_layout
from fleet_sim.v5.rollouts_v53 import generate_mission_examples_v53
from fleet_sim.v5.v53 import (FEATURE_NAMES_V53, LearnedControllerV53,
                              candidate_actions_v53, encode_action_v53,
                              trajectory_metrics)


class V53Tests(unittest.TestCase):
    def _sim(self, seed=123):
        config = ExplorationConfig(mission_minutes=30)
        latent = generate_latent("warehouse", seed, 30)
        sim = ExplorationSimulator(get_layout("warehouse"), latent,
                                   POLICIES["risk_adaptive"], config)
        sim.run_until(240)
        return sim

    def test_pruned_candidates_and_trajectory_features(self):
        sim = self._sim()
        actions, pruned = candidate_actions_v53(sim, 240)
        self.assertLessEqual(len(actions), 8)
        self.assertGreaterEqual(pruned, 0)
        self.assertTrue(any(a.target is not None for a in actions))
        encoded = encode_action_v53(sim, actions[0], pruned_count=pruned)
        self.assertEqual(len(encoded), len(FEATURE_NAMES_V53))
        self.assertEqual(len(encoded), 109)
        for action in actions:
            self.assertGreaterEqual(
                trajectory_metrics(sim, action, 240)["exposure"], 0)

    def test_trajectory_features_do_not_use_hidden_state(self):
        sim = self._sim()
        actions, pruned = candidate_actions_v53(sim, 240)
        action = next(a for a in actions if a.target is not None)
        before = encode_action_v53(sim, action, pruned_count=pruned)
        mutated = copy.deepcopy(sim)
        # Mutate hidden/latent state while holding observable belief,
        # tracks, estimated pose, and task state fixed.
        mutated.true_blocked = {(0, 0), (1, 1), (2, 2)}
        mutated.x += 3.0
        mutated.y -= 2.0
        mutated.error_x -= 3.0
        mutated.error_y += 2.0
        if hasattr(mutated, "humans"):
            mutated.humans = []
        after = encode_action_v53(mutated, action, pruned_count=pruned)
        # Base features use estimated pose, which is unchanged because
        # true pose and error moved together; trajectory features use
        # tracks/belief only.
        self.assertTrue((before == after).all())

    def test_physical_safety_parameters_match_v51_champion(self):
        controller = LearnedControllerV53.__new__(LearnedControllerV53)
        policy = controller._physical_policy()
        self.assertEqual(policy.speed_factor, 0.94)
        self.assertEqual(policy.yield_distance_m, 1.55)
        self.assertEqual(policy.desired_human_distance_m, 1.30)
        self.assertEqual(policy.dynamic_inflation_cells, 2)
        self.assertEqual(policy.wait_before_reroute_s, 22.0)
        self.assertEqual(policy.wait_before_defer_s, 65.0)

    def test_multi_horizon_counterfactual_examples(self):
        out = generate_mission_examples_v53({
            "family": "warehouse", "seed": 970001, "split": "train",
            "behavior": "risk_adaptive", "stress": "high_humans",
            "mission_minutes": 30, "horizon_s": 300, "max_decisions": 2})
        self.assertGreater(len(out["rows"]), 2)
        self.assertTrue(all(r["dataset_version"] == "v5.3-counterfactual-1"
                            for r in out["rows"]))
        self.assertTrue(all(len(r["feature_vector"]) == 109
                            for r in out["rows"]))
        self.assertTrue(all(r["rollout_count"] == 2 for r in out["rows"]))
        self.assertTrue(all("horizon_return_60s" in r for r in out["rows"]))


if __name__ == "__main__":
    unittest.main()
