import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fleet_sim.analysis import bootstrap_mean_ci, paired_deltas, wilson_interval
from fleet_sim.engine import (ADAPTIVE, BASELINE, SimConfig, _resolve_incident,
                              generate_scenario, simulate_shift)
from fleet_sim.layouts import all_layouts, astar, get_layout, validate_layout


class LayoutTests(unittest.TestCase):
    def test_all_layouts_are_valid(self):
        self.assertEqual(
            {layout.layout_id for layout in all_layouts()},
            {"warehouse", "construction", "industrial"})
        for layout in all_layouts():
            with self.subTest(layout=layout.layout_id):
                self.assertEqual(validate_layout(layout), [])
                self.assertEqual(len(layout.checkpoints), 18)
                self.assertEqual(len(layout.docks), 4)
                self.assertGreaterEqual(len(layout.bottlenecks), 2)

    def test_routes_are_spatial_and_valid(self):
        for layout in all_layouts():
            for dock in layout.docks:
                for checkpoint in layout.checkpoints:
                    route = layout.route(dock.node_id, checkpoint.node_id)
                    self.assertGreater(route.distance_m, 0)
                    self.assertGreaterEqual(route.narrow_fraction, 0)
                    self.assertLessEqual(route.narrow_fraction, 1)
                    self.assertEqual(route.cells[0], dock.cell)
                    self.assertEqual(route.cells[-1], checkpoint.cell)
                    for cell in route.cells:
                        self.assertNotIn(cell, layout.exclusion)

    def test_astar_finds_path_and_respects_walls(self):
        layout = get_layout("warehouse")
        start = layout.docks[0].cell
        goal = layout.checkpoints[-1].cell
        path = astar(start, goal, layout.blocked, inflation=1)
        self.assertIsNotNone(path)
        self.assertEqual(path[0], start)
        self.assertEqual(path[-1], goal)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.layout = get_layout("construction")
        self.scenario = generate_scenario(self.layout, seed=424242)

    def test_scenario_generation_is_reproducible(self):
        again = generate_scenario(self.layout, seed=424242)
        self.assertEqual(self.scenario, again)
        self.assertEqual(len(self.scenario.tasks), 112)

    def test_shift_is_reproducible_and_denominators_hold(self):
        first = simulate_shift(self.scenario, ADAPTIVE, fleet_size=3)
        second = simulate_shift(self.scenario, ADAPTIVE, fleet_size=3)
        self.assertEqual(first.metrics(), second.metrics())
        self.assertEqual(first.scheduled_tasks, 112)
        self.assertEqual(
            first.completed_tasks
            + sum(t.status == "failed" for t in first.tasks)
            + sum(t.status == "incomplete" for t in first.tasks),
            112)
        metrics = first.metrics()
        for key in ("completion_rate", "sla_rate", "auto_recovery_rate",
                    "robot_utilization"):
            self.assertGreaterEqual(metrics[key], 0)
            self.assertLessEqual(metrics[key], 1.25)
        self.assertTrue(math.isfinite(metrics["cost_per_completed"]))

    def test_paired_policies_share_exogenous_scenario(self):
        baseline = simulate_shift(self.scenario, BASELINE, fleet_size=3)
        adaptive = simulate_shift(self.scenario, ADAPTIVE, fleet_size=3)
        self.assertEqual(
            [(t.task_id, t.checkpoint, t.release_min, t.deadline_min)
             for t in baseline.tasks],
            [(t.task_id, t.checkpoint, t.release_min, t.deadline_min)
             for t in adaptive.tasks])

    def test_fleet_sizes_run(self):
        for fleet_size in (1, 2, 3, 4):
            result = simulate_shift(
                self.scenario, ADAPTIVE, fleet_size=fleet_size)
            self.assertEqual(result.scheduled_tasks, 112)
            self.assertGreaterEqual(result.completed_tasks, 0)
            self.assertLessEqual(result.completed_tasks, 112)

    def test_battery_and_charging_are_modeled(self):
        low_battery = replace(
            self.scenario, starting_battery=(24.0, 25.0, 26.0, 27.0))
        result = simulate_shift(low_battery, ADAPTIVE, fleet_size=3)
        self.assertGreater(result.charging_min, 0)

    def test_priority_assignment_does_not_starve_all_routine_work(self):
        result = simulate_shift(self.scenario, ADAPTIVE, fleet_size=3)
        routine = [task for task in result.tasks if not task.priority]
        self.assertGreater(
            sum(task.status == "completed" for task in routine), 0)

    def test_escalation_threshold_changes_operator_engagement(self):
        task = self.scenario.tasks[0]
        fast = _resolve_incident(
            "temporary_blockage", severity=0.9, recovery_uniform=0.99,
            task=task, policy=ADAPTIVE,
            config=replace(SimConfig(), escalation_multiplier=0.4))
        slow = _resolve_incident(
            "temporary_blockage", severity=0.9, recovery_uniform=0.99,
            task=task, policy=ADAPTIVE,
            config=replace(SimConfig(), escalation_multiplier=2.0))
        self.assertTrue(fast.intervention)
        self.assertGreater(fast.operator_min, 0)
        self.assertNotEqual(fast.delay_min, slow.delay_min)

    def test_invalid_fleet_size_rejected(self):
        with self.assertRaises(ValueError):
            simulate_shift(self.scenario, ADAPTIVE, fleet_size=5)


class StatisticsTests(unittest.TestCase):
    def test_wilson_interval_bounds(self):
        low, high = wilson_interval(90, 100)
        self.assertLess(low, 0.9)
        self.assertGreater(high, 0.9)
        self.assertGreaterEqual(low, 0)
        self.assertLessEqual(high, 1)

    def test_bootstrap_interval_is_ordered_and_reproducible(self):
        values = [1.0, 2.0, 3.0, 4.0, 9.0]
        first = bootstrap_mean_ci(values, seed=11, samples=500)
        second = bootstrap_mean_ci(values, seed=11, samples=500)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])

    def test_paired_deltas_require_matching_shifts(self):
        layout = get_layout("warehouse")
        scenarios = [generate_scenario(layout, seed=100 + i)
                     for i in range(3)]
        baseline = [simulate_shift(s, BASELINE, 3) for s in scenarios]
        adaptive = [simulate_shift(s, ADAPTIVE, 3) for s in scenarios]
        deltas = paired_deltas(baseline, adaptive)
        self.assertEqual(deltas["completion_rate"]["paired_shifts"], 3)
        with self.assertRaises(ValueError):
            paired_deltas(baseline, adaptive[:2])


if __name__ == "__main__":
    unittest.main()
