import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fleet_sim.exploration import (
    BLOCKED, FREE, POLICY_ORDER, UNKNOWN, ExplorationConfig,
    ExplorationSimulator, POLICIES, HumanTrack, generate_latent,
    paired_deltas, reachable_free_cells, segment_min_distance,
    simulate_mission, summarize_results)
from fleet_sim.layouts import HEIGHT, WIDTH, get_layout


class ExplorationV4Tests(unittest.TestCase):
    def test_initial_belief_is_unknown_except_local_sensing(self):
        layout = get_layout("construction")
        latent = generate_latent("construction", 3)
        sim = ExplorationSimulator(
            layout, latent, POLICIES["risk_adaptive"], ExplorationConfig())
        self.assertTrue((sim.belief == UNKNOWN).all())
        sim.sense(0.0)
        observed = int((sim.belief != UNKNOWN).sum())
        self.assertGreater(observed, 20)
        self.assertLess(observed, WIDTH * HEIGHT // 4)
        far_checkpoint = max(
            layout.checkpoints,
            key=lambda node: math.hypot(node.cell[0] - sim.start_cell[0],
                                        node.cell[1] - sim.start_cell[1]))
        self.assertNotIn(far_checkpoint.node_id, sim.discovered)

    def test_humans_are_not_written_into_static_belief(self):
        layout = get_layout("warehouse")
        latent = generate_latent("warehouse", 2)
        sim = ExplorationSimulator(
            layout, latent, POLICIES["risk_adaptive"], ExplorationConfig())
        sim.sense(0.0)
        # Place an active human in observed free space and sense again.  The
        # static belief at that cell must remain free; the human belongs in
        # the dynamic track layer only.
        human = sim.humans[0]
        human.active = True
        human.x, human.y = sim.x + 1.0, sim.y
        sim.sense(5.0)
        from fleet_sim.exploration import cell_of_xy
        cell = cell_of_xy(human.x, human.y)
        self.assertNotEqual(int(sim.belief[cell[1], cell[0]]), BLOCKED)
        self.assertIn(human.spec.human_id, sim.tracks)

    def test_paired_latent_scenario_is_identical_across_policies(self):
        latent = generate_latent("industrial", 4)
        config = ExplorationConfig(mission_minutes=3)
        results = [simulate_mission("industrial", 4, policy, config, latent)
                   for policy in POLICY_ORDER]
        self.assertEqual(len({result.scenario_id for result in results}), 1)
        self.assertEqual(len({result.seed for result in results}), 1)

    def test_coverage_denominator_is_reachable_free_cells(self):
        layout = get_layout("warehouse")
        reachable = reachable_free_cells(layout, layout.docks[0].cell)
        result = simulate_mission(
            "warehouse", 1, "risk_adaptive",
            ExplorationConfig(mission_minutes=2))
        self.assertEqual(result.metrics["reachable_free_cells"],
                         len(reachable))
        self.assertGreaterEqual(result.metrics["coverage_final"], 0.0)
        self.assertLessEqual(result.metrics["coverage_final"], 1.0)

    def test_short_mission_metrics_are_bounded(self):
        result = simulate_mission(
            "construction", 1, "info_reroute",
            ExplorationConfig(mission_minutes=5))
        metrics = result.metrics
        self.assertLessEqual(metrics["checkpoints_discovered"], 18)
        self.assertLessEqual(metrics["checkpoints_inspected"],
                             metrics["checkpoints_discovered"])
        self.assertGreaterEqual(metrics["map_accuracy"], 0.0)
        self.assertLessEqual(metrics["map_accuracy"], 1.0)
        self.assertGreaterEqual(metrics["distance_m"], 0.0)

    def test_dynamic_change_cells_are_not_checkpoints_or_docks(self):
        for layout_id in ("warehouse", "construction", "industrial"):
            layout = get_layout(layout_id)
            node_cells = {node.cell for node in layout.checkpoints + layout.docks}
            latent = generate_latent(layout_id, 5)
            self.assertTrue(set(latent.change_cells).isdisjoint(node_cells))
            self.assertTrue(all(cell not in layout.blocked
                                for cell in latent.change_cells))

    def test_summary_and_paired_deltas(self):
        config = ExplorationConfig(mission_minutes=2)
        results = []
        for replication in range(2):
            latent = generate_latent("warehouse", replication)
            for policy in POLICY_ORDER:
                results.append(simulate_mission(
                    "warehouse", replication, policy, config, latent))
        summary = summarize_results(results)
        self.assertEqual(set(summary), set(POLICY_ORDER))
        for policy in POLICY_ORDER:
            self.assertEqual(summary[policy]["missions"], 2)
            low, high = summary[policy]["coverage_final_bootstrap95"]
            self.assertLessEqual(low, high)
        deltas = paired_deltas(results)
        self.assertEqual(
            deltas["risk_adaptive_minus_nearest_wait"]["pairs"], 2)

    def test_motion_substep_and_swept_collision_geometry(self):
        self.assertLessEqual(ExplorationConfig().motion_dt_s, 0.5)
        distance, fraction = segment_min_distance(
            (0.0, 0.0), (2.0, 0.0), (1.0, -1.0), (1.0, 1.0))
        self.assertAlmostEqual(distance, 0.0)
        self.assertAlmostEqual(fraction, 0.5)

    def test_unpredictable_human_avoids_robot(self):
        layout = get_layout("warehouse")
        latent = generate_latent("warehouse", 2)
        sim = ExplorationSimulator(
            layout, latent, POLICIES["risk_adaptive"], ExplorationConfig())
        human = next(h for h in sim.humans if h.spec.kind == "unpredictable")
        human.active = True
        human.x, human.y = sim.x + 1.0, sim.y
        vx, vy = sim._choose_human_velocity(human, -1.0, 0.0, 0.5)
        clearance, _ = segment_min_distance(
            (human.x, human.y), (human.x + vx * 0.5, human.y + vy * 0.5),
            (sim.x, sim.y), (sim.x, sim.y))
        self.assertGreaterEqual(clearance, 0.52)

    def test_track_velocity_uses_observations_only(self):
        layout = get_layout("warehouse")
        latent = generate_latent("warehouse", 2)
        sim = ExplorationSimulator(
            layout, latent, POLICIES["risk_adaptive"], ExplorationConfig())
        human = sim.humans[0]
        human.active = True
        human.x, human.y = sim.x + 1.0, sim.y
        human.vx, human.vy = -1.2, 0.0  # true velocity must not leak
        sim._update_human_tracks(0.0)
        track = sim.tracks[human.spec.human_id]
        self.assertEqual((track.vx, track.vy), (0.0, 0.0))
        human.x += 0.8
        human.vx = -1.2
        sim._update_human_tracks(1.0)
        self.assertGreater(sim.tracks[human.spec.human_id].vx, 0.1)

    def test_inspection_pause_preserves_remaining_work(self):
        layout = get_layout("warehouse")
        latent = generate_latent("warehouse", 2)
        sim = ExplorationSimulator(
            layout, latent, POLICIES["risk_adaptive"], ExplorationConfig())
        sim.sense(0.0)
        checkpoint_id = layout.checkpoints[0].node_id
        sim._start_inspection(checkpoint_id, 10.0)
        conflict = HumanTrack("H99", sim.x + 0.8, sim.y, -0.5, 0.0, 20.0)
        sim.tracks[conflict.human_id] = conflict
        self.assertTrue(sim._interrupt_inspection(conflict, 40.0))
        self.assertIsNone(sim.inspection_until)
        self.assertEqual(sim.pending_resume_checkpoint, checkpoint_id)
        self.assertAlmostEqual(
            sim.inspection_remaining_s[checkpoint_id],
            sim.config.inspection_seconds - 30.0)
        self.assertEqual(sim.metrics["inspection_pauses"], 1)

    def test_pull_aside_route_clears_predicted_human(self):
        layout = get_layout("warehouse")
        latent = generate_latent("warehouse", 2)
        sim = ExplorationSimulator(
            layout, latent, POLICIES["risk_adaptive"], ExplorationConfig())
        sim.sense(0.0)
        conflict = HumanTrack("H99", sim.x + 0.9, sim.y, -0.4, 0.0, 0.0)
        sim.tracks[conflict.human_id] = conflict
        target = sim._pull_aside_target(conflict, 0.0)
        self.assertIsNotNone(target)
        if len(target.path) > 2:
            self.assertGreaterEqual(
                sim._path_track_clearance(target.path[2:], 0.0), 0.64)

    def test_collision_is_deployment_ending_hard_gate(self):
        layout = get_layout("warehouse")
        latent = generate_latent("warehouse", 2)
        sim = ExplorationSimulator(
            layout, latent, POLICIES["risk_adaptive"], ExplorationConfig())
        human = sim.humans[0]
        human.active = True
        sim._prev_robot_pos = (sim.x - 0.5, sim.y)
        sim._prev_human_pos = {human.spec.human_id: (sim.x, sim.y - 0.5)}
        human.x, human.y = sim.x, sim.y + 0.5
        sim.x += 0.5
        sim._record_swept_safety(10.0)
        self.assertEqual(sim.metrics["collisions"], 1)
        self.assertEqual(sim.metrics["deployment_ending_failure"], 1)
        self.assertEqual(sim.metrics["safety_gate_pass"], 0)
        self.assertTrue(sim._collision_stop)


if __name__ == "__main__":
    unittest.main()
