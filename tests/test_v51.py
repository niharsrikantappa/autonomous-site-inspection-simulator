import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fleet_sim.exploration import POLICIES, ExplorationConfig, ExplorationSimulator, generate_latent
from fleet_sim.layouts import get_layout
from fleet_sim.v5.observations import CandidateAction, observable_context
from fleet_sim.v5.rollouts_v51 import generate_mission_examples_v51
from fleet_sim.v5.v51 import (HybridControllerV51, candidate_actions_v51,
                              filter_actions_v51, mask_wait_stop)


class V51Tests(unittest.TestCase):
    def _sim(self, seed=123):
        config = ExplorationConfig(mission_minutes=30)
        latent = generate_latent("warehouse", seed, 30)
        sim = ExplorationSimulator(get_layout("warehouse"), latent,
                                   POLICIES["risk_adaptive"], config)
        sim.run_until(240)
        return sim

    def test_candidate_set_has_explicit_congestion_actions(self):
        sim = self._sim()
        actions = candidate_actions_v51(sim, 240)
        types = {a.action_type for a in actions}
        self.assertIn("YIELD", types)
        self.assertIn("WAIT", types)
        self.assertTrue(types & {"EXPLORE", "INSPECT", "REROUTE"})
        self.assertLessEqual(len(actions), 10)

    def test_wait_stop_masking_prevents_idle_loop(self):
        sim = self._sim()
        actions = candidate_actions_v51(sim, 240)
        ctx = observable_context(sim, 240)
        ctx["conflict_ttc"] = 10.0
        masked = mask_wait_stop(actions, ctx, consecutive_waits=0)
        self.assertNotIn("WAIT", {a.action_type for a in masked})
        self.assertNotIn("STOP", {a.action_type for a in masked})
        ctx["conflict_ttc"] = 1.0
        masked = mask_wait_stop(actions, ctx, consecutive_waits=1)
        self.assertNotIn("WAIT", {a.action_type for a in masked})
        self.assertNotIn("STOP", {a.action_type for a in masked})

    def test_degraded_safety_filter_rejects_unknown_route(self):
        sim = self._sim()
        actions = candidate_actions_v51(sim, 240)
        target_actions = [a for a in actions if a.path]
        if not target_actions:
            self.skipTest("no target action in fixture")
        action = target_actions[0]
        for x, y in action.path:
            sim.belief[y, x] = 0
            sim.confidence[y, x] = 0.1
        sim.pose_uncertainty_m = 0.9
        feasible, rejected = filter_actions_v51(sim, [action], 240)
        self.assertIn(action, rejected)
        self.assertEqual(feasible, [])

    def test_hybrid_v51_safety_invariant_and_earlier_reroute(self):
        controller = HybridControllerV51()
        for mode in ("nearest_wait", "info_reroute", "risk_adaptive"):
            policy = controller._policy_for(mode)
            self.assertEqual(policy.yield_distance_m,
                             POLICIES["risk_adaptive"].yield_distance_m)
            self.assertEqual(policy.desired_human_distance_m,
                             POLICIES["risk_adaptive"].desired_human_distance_m)
            self.assertLessEqual(policy.wait_before_reroute_s, 55)
        cautious = controller._policy_for("cautious")
        self.assertGreaterEqual(cautious.yield_distance_m,
                                POLICIES["risk_adaptive"].yield_distance_m)
        self.assertLessEqual(cautious.speed_factor,
                             POLICIES["risk_adaptive"].speed_factor)

    def test_targeted_counterfactual_examples(self):
        out = generate_mission_examples_v51({
            "family": "warehouse", "seed": 830001, "split": "train",
            "behavior": "risk_adaptive", "stress": "high_humans",
            "mission_minutes": 30, "horizon_s": 120, "max_decisions": 3})
        self.assertGreater(len(out["rows"]), 3)
        self.assertTrue(all(r["dataset_version"] == "v5.1-counterfactual-1"
                            for r in out["rows"]))
        self.assertTrue(all("deferral_delta" in r and "safety_stop_delta" in r
                            for r in out["rows"]))


if __name__ == "__main__":
    unittest.main()
