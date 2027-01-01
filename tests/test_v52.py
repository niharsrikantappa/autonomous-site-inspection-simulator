import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fleet_sim.exploration import POLICIES, ExplorationConfig, ExplorationSimulator, generate_latent
from fleet_sim.layouts import get_layout
from fleet_sim.v5.observations import observable_context
from fleet_sim.v5.rollouts_v52 import generate_mission_examples_v52
from fleet_sim.v5.v52 import (FEATURE_NAMES_V52, HybridControllerV52,
                              LearnedControllerV52, candidate_actions_v52,
                              congestion_metrics, encode_action_v52,
                              mask_wait_stop_v52)


class V52Tests(unittest.TestCase):
    def _sim(self, seed=123):
        config = ExplorationConfig(mission_minutes=30)
        latent = generate_latent("warehouse", seed, 30)
        sim = ExplorationSimulator(get_layout("warehouse"), latent,
                                   POLICIES["risk_adaptive"], config)
        sim.run_until(240)
        return sim

    def test_congestion_candidates_and_features(self):
        sim = self._sim()
        actions = candidate_actions_v52(sim, 240)
        self.assertLessEqual(len(actions), 12)
        self.assertTrue(any(a.target is not None for a in actions))
        encoded = encode_action_v52(sim, actions[0])
        self.assertEqual(len(encoded), len(FEATURE_NAMES_V52))
        self.assertEqual(len(encoded), 103)
        for action in actions:
            metrics = congestion_metrics(sim, action, 240)
            self.assertGreaterEqual(metrics["score"], 0)

    def test_stricter_anti_wait_mask(self):
        sim = self._sim()
        actions = candidate_actions_v52(sim, 240)
        ctx = observable_context(sim, 240)
        ctx["conflict_ttc"] = 2.0
        masked = mask_wait_stop_v52(actions, ctx, 0, 0)
        self.assertNotIn("WAIT", {a.action_type for a in masked})
        ctx["conflict_ttc"] = 1.0
        masked = mask_wait_stop_v52(actions, ctx, 0, 25)
        self.assertNotIn("WAIT", {a.action_type for a in masked})
        self.assertNotIn("STOP", {a.action_type for a in masked})

    def test_physical_safety_parameters_not_loosened(self):
        controller = LearnedControllerV52.__new__(LearnedControllerV52)
        policy = controller._physical_policy()
        self.assertEqual(policy.speed_factor, 0.94)
        self.assertEqual(policy.yield_distance_m, 1.55)
        self.assertEqual(policy.desired_human_distance_m, 1.30)
        self.assertEqual(policy.dynamic_inflation_cells, 2)
        self.assertLess(policy.wait_before_reroute_s, 22)
        hybrid = HybridControllerV52()
        for mode in ("nearest_wait", "info_reroute", "risk_adaptive"):
            hp = hybrid._policy_for(mode)
            self.assertEqual(hp.yield_distance_m,
                             POLICIES["risk_adaptive"].yield_distance_m)
            self.assertEqual(hp.desired_human_distance_m,
                             POLICIES["risk_adaptive"].desired_human_distance_m)

    def test_targeted_counterfactual_examples(self):
        out = generate_mission_examples_v52({
            "family": "warehouse", "seed": 910001, "split": "train",
            "behavior": "risk_adaptive", "stress": "high_humans",
            "mission_minutes": 30, "horizon_s": 120, "max_decisions": 3})
        self.assertGreater(len(out["rows"]), 3)
        self.assertTrue(all(r["dataset_version"] == "v5.2-counterfactual-1"
                            for r in out["rows"]))
        self.assertTrue(all(len(r["feature_vector"]) == 103
                            for r in out["rows"]))


if __name__ == "__main__":
    unittest.main()
