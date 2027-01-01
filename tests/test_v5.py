import copy
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fleet_sim.exploration import (POLICIES, ExplorationConfig,
                                   ExplorationSimulator, generate_latent)
from fleet_sim.layouts import get_layout
from fleet_sim.v5.hybrid_policy import HybridController
from fleet_sim.v5.observations import (FEATURE_NAMES, candidate_actions,
                                       encode_action, observable_context)
from fleet_sim.v5.procedural_layouts import generate_layout, validate_procedural
from fleet_sim.v5.rollouts import generate_mission_examples
from fleet_sim.v5.safety import filter_actions


class V5Tests(unittest.TestCase):
    def test_procedural_layouts_valid_and_deterministic(self):
        for family in ("warehouse", "construction", "industrial"):
            a = generate_layout(family, 12345)
            b = generate_layout(family, 12345)
            self.assertEqual(a.blocked, b.blocked)
            self.assertEqual(validate_procedural(a), [])
            self.assertEqual(validate_procedural(generate_layout(family, 999, ood=True)), [])

    def test_feature_schema_and_no_hidden_ground_truth_leakage(self):
        config = ExplorationConfig(mission_minutes=15)
        latent = generate_latent("warehouse", 77, 15)
        sim = ExplorationSimulator(get_layout("warehouse"), latent,
                                   POLICIES["risk_adaptive"], config)
        sim.run_until(240)
        actions = candidate_actions(sim, 240)
        ctx = observable_context(sim, 240)
        before = encode_action(sim, actions[0], ctx)
        self.assertEqual(len(before), len(FEATURE_NAMES))
        # Mutate only hidden/unobserved ground truth and future latent state.
        # Observable belief, tracks, estimated pose, and task state are unchanged.
        sim.layout = generate_layout("industrial", 424242)
        sim.latent = generate_latent("industrial", 78, 15)
        sim.true_pos = (1.0, 1.0)
        sim.error_x = 9.0; sim.error_y = -9.0
        after = encode_action(sim, actions[0], ctx)
        self.assertTrue((before == after).all())

    def test_clone_resume_deterministic(self):
        config = ExplorationConfig(mission_minutes=15)
        latent = generate_latent("warehouse", 88, 15)
        sim = ExplorationSimulator(get_layout("warehouse"), latent,
                                   POLICIES["risk_adaptive"], config)
        sim.run_until(300)
        clone = sim.clone()
        sim.run_until(900); clone.run_until(900)
        self.assertEqual(sim.finish().metrics["distance_m"],
                         clone.finish().metrics["distance_m"])

    def test_hybrid_anti_thrashing_and_safety_invariant(self):
        controller = HybridController()
        for mode in ("nearest_wait", "info_reroute", "risk_adaptive"):
            policy = controller._policy_for(mode)
            self.assertEqual(policy.yield_distance_m,
                             POLICIES["risk_adaptive"].yield_distance_m)
            self.assertEqual(policy.speed_factor,
                             POLICIES["risk_adaptive"].speed_factor)
        self.assertGreaterEqual(controller.dwell_s, 90)
        self.assertGreaterEqual(controller.cooldown_s, 45)

    def test_safety_filter_rejects_blocked_route(self):
        config = ExplorationConfig(mission_minutes=15)
        latent = generate_latent("warehouse", 99, 15)
        sim = ExplorationSimulator(get_layout("warehouse"), latent,
                                   POLICIES["risk_adaptive"], config)
        sim.run_until(180)
        actions = candidate_actions(sim, 180)
        target_actions = [a for a in actions if a.path]
        if target_actions:
            x, y = target_actions[0].path[len(target_actions[0].path)//2]
            sim.belief[y, x] = 2; sim.confidence[y, x] = 0.99
            feasible, rejected = filter_actions(sim, actions, 180)
            self.assertIn(target_actions[0], rejected)
            self.assertTrue(feasible)

    def test_counterfactual_examples_grouped(self):
        out = generate_mission_examples({
            "family":"warehouse","seed":100001,"split":"train",
            "behavior":"risk_adaptive","mission_minutes":30,
            "horizon_s":120,"decision_interval_s":60,"max_decisions":4})
        self.assertGreater(len(out["rows"]), 4)
        self.assertTrue(all(r["split"] == "train" for r in out["rows"]))
        self.assertTrue(all(len(r["feature_vector"]) == len(FEATURE_NAMES)
                            for r in out["rows"]))

    def test_end_to_end_train_checkpoint_mission(self):
        try:
            import torch  # noqa
        except Exception:
            self.skipTest("torch not installed")
        from fleet_sim.v5.learned_policy import LearnedController
        from fleet_sim.v5.procedural_layouts import scenario_for
        from fleet_sim.v5.training import train_model
        from fleet_sim.exploration import simulate_layout_mission
        rows = []
        for split, seed in (("train",100001),("validation",200001),("test",300001)):
            rows += generate_mission_examples({
                "family":"warehouse","seed":seed,"split":split,
                "behavior":"risk_adaptive","mission_minutes":30,
                "horizon_s":120,"decision_interval_s":60,"max_decisions":5})["rows"]
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            result = train_model(rows, checkpoint, epochs=2, batch_size=64,
                                 hidden=(64,64,32))
            self.assertTrue(checkpoint.exists())
            self.assertGreater(result["parameters"], 0)
            layout, latent, config = scenario_for("warehouse", 500000,
                                                  mission_minutes=15)
            mission = simulate_layout_mission(
                layout, latent, "learned_mlp", config,
                controller=LearnedController(str(checkpoint)))
            self.assertIn("safety_gate_pass", mission.metrics)
            self.assertGreater(mission.metrics["learned_decisions"], 0)


if __name__ == "__main__":
    unittest.main()
