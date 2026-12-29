import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fleet_sim.deployment import (  # noqa: E402
    ACCELERATED, ADAPTIVE_OPS, CONSERVATIVE, STRATEGIES, STRATEGY_ORDER,
    DeploymentConfig, demand_for_day, evaluate_gates, generate_latent,
    learning_factor, operator_queue_waits, regression_level,
    simulate_deployment, summarize_deployments, update_map_staleness)
from fleet_sim.layouts import get_layout  # noqa: E402


class DemandAndLearningTests(unittest.TestCase):
    def test_demand_ramp_and_seasonality(self):
        config = DeploymentConfig()
        early = demand_for_day(3, ADAPTIVE_OPS, 1.0, config)   # Wednesday
        late = demand_for_day(87, ADAPTIVE_OPS, 1.0, config)   # Wednesday
        self.assertGreater(late, early)
        weekday = demand_for_day(87, ADAPTIVE_OPS, 1.0, config)
        sunday = demand_for_day(91 - 7, ADAPTIVE_OPS, 1.0, config)
        # Day 84 is a Sunday in the seven-day operating cycle.
        self.assertLess(demand_for_day(84, ADAPTIVE_OPS, 1.0, config), weekday)
        self.assertGreater(sunday, 0)
        accelerated = demand_for_day(30, ACCELERATED, 1.0, config)
        conservative = demand_for_day(30, CONSERVATIVE, 1.0, config)
        self.assertGreater(accelerated, conservative)

    def test_demand_multiplier_and_cap(self):
        config = replace(DeploymentConfig(), demand_multiplier=3.0)
        self.assertLessEqual(
            demand_for_day(90, ACCELERATED, 1.5, config), config.max_tasks)

    def test_learning_is_bounded_and_diminishing(self):
        factors = [learning_factor(day, ADAPTIVE_OPS)
                   for day in (1, 10, 30, 60, 90, 365)]
        self.assertEqual(factors[0], 1.0)
        self.assertTrue(all(a >= b for a, b in zip(factors, factors[1:])))
        self.assertGreaterEqual(factors[-1],
                                1.0 - ADAPTIVE_OPS.learning_strength)
        gains = [a - b for a, b in zip(factors, factors[1:])]
        self.assertGreater(gains[0], gains[-1])


class MapAndReleaseTests(unittest.TestCase):
    def test_map_staleness_accumulates_and_caps(self):
        staleness = 0.05
        for _ in range(200):
            staleness = update_map_staleness(staleness, 0.026, 0.5)
        self.assertEqual(staleness, 1.0)
        faster = update_map_staleness(
            0.05, 0.026, 0.5, replace(DeploymentConfig(),
                                      map_drift_multiplier=1.6))
        slower = update_map_staleness(
            0.05, 0.026, 0.5, replace(DeploymentConfig(),
                                      map_drift_multiplier=0.6))
        self.assertGreater(faster, slower)

    def test_regression_timing_exposure_and_rollback(self):
        severities = (0.8, 0.0, 0.0)
        # Accelerated adopts on release day with full exposure.
        self.assertGreater(
            regression_level(21, severities, ACCELERATED), 0.5)
        # Adaptive canary exposure is lower on the same latent severity.
        self.assertLess(
            regression_level(23, severities, ADAPTIVE_OPS),
            regression_level(21, severities, ACCELERATED))
        # Conservative delays adoption.
        self.assertEqual(regression_level(21, severities, CONSERVATIVE), 0.0)
        self.assertGreater(
            regression_level(28, severities, CONSERVATIVE), 0.0)
        # Rollback removes the regression after the strategy window.
        self.assertEqual(regression_level(40, severities, ACCELERATED), 0.0)
        self.assertEqual(regression_level(40, severities, ADAPTIVE_OPS), 0.0)


class OperatorQueueTests(unittest.TestCase):
    def test_queue_wait_with_finite_capacity(self):
        requests = [(0.0, 10.0), (1.0, 10.0), (2.0, 10.0)]
        one = operator_queue_waits(requests, operators=1)
        two = operator_queue_waits(requests, operators=2)
        three = operator_queue_waits(requests, operators=3)
        self.assertEqual(one, [0.0, 9.0, 18.0])
        self.assertEqual(two, [0.0, 0.0, 8.0])
        self.assertEqual(three, [0.0, 0.0, 0.0])

    def test_queue_rejects_zero_operators(self):
        with self.assertRaises(ValueError):
            operator_queue_waits([(0.0, 5.0)], operators=0)


class GateTests(unittest.TestCase):
    def _windows(self):
        base = {
            "completion_rate": 0.99, "sla_rate": 0.95,
            "interventions_per_task": 0.10, "auto_recovery_rate": 0.90,
            "operator_min_per_completed": 1.2, "availability": 0.98,
            "cost_per_completed": 10.0, "findings_acted_rate": 0.60,
        }
        return {"day30": dict(base), "day60": dict(base),
                "day90": dict(base)}

    def test_all_gates_pass_when_thresholds_met(self):
        gates = evaluate_gates(self._windows(),
                               {"day30": 0, "day60": 0, "day90": 0})
        self.assertTrue(all(gates.values()))

    def test_safety_gate_is_absolute(self):
        gates = evaluate_gates(self._windows(),
                               {"day30": 0, "day60": 1, "day90": 1})
        self.assertTrue(gates["day30"])
        self.assertFalse(gates["day60"])
        self.assertFalse(gates["day90"])
        self.assertFalse(gates["all_gates"])

    def test_metric_failure_fails_gate(self):
        windows = self._windows()
        windows["day90"]["cost_per_completed"] = 13.0
        gates = evaluate_gates(windows,
                               {"day30": 0, "day60": 0, "day90": 0})
        self.assertFalse(gates["day90"])
        self.assertFalse(gates["all_gates"])


class DeploymentSimulationTests(unittest.TestCase):
    def setUp(self):
        self.layout = get_layout("construction")
        self.latent = generate_latent(self.layout, replication=3)

    def test_paired_latent_scenario_is_identical_across_strategies(self):
        again = generate_latent(self.layout, replication=3)
        self.assertEqual(self.latent.fingerprint(), again.fingerprint())
        results = {name: simulate_deployment(self.latent, STRATEGIES[name])
                   for name in STRATEGY_ORDER}
        self.assertEqual({result.seed for result in results.values()},
                         {self.latent.seed})

    def test_deployment_is_reproducible_and_denominators_hold(self):
        first = simulate_deployment(self.latent, ADAPTIVE_OPS)
        second = simulate_deployment(self.latent, ADAPTIVE_OPS)
        self.assertEqual(first.totals(), second.totals())
        self.assertEqual(len(first.daily), 90)
        totals = first.totals()
        self.assertEqual(
            totals["scheduled_tasks"],
            sum(day["scheduled_tasks"] for day in first.daily))
        self.assertLessEqual(totals["completed_tasks"],
                             totals["scheduled_tasks"])
        self.assertLessEqual(totals["on_time_tasks"],
                             totals["completed_tasks"])
        for key in ("completion_rate", "sla_rate", "auto_recovery_rate",
                    "availability", "findings_acted_rate",
                    "operator_utilization"):
            self.assertGreaterEqual(totals[key], 0.0, key)
            self.assertLessEqual(totals[key], 1.0, key)
        self.assertTrue(math.isfinite(totals["cost_per_completed"]))
        self.assertGreater(totals["total_cost"], 0)

    def test_strategy_tradeoffs_are_real(self):
        results = {name: simulate_deployment(self.latent, STRATEGIES[name])
                   for name in STRATEGY_ORDER}
        scheduled = {name: r.totals()["scheduled_tasks"]
                     for name, r in results.items()}
        self.assertGreater(scheduled["accelerated"],
                           scheduled["adaptive_ops"])
        self.assertGreater(scheduled["adaptive_ops"],
                           scheduled["conservative"])
        # Adaptive operations pays for spare/refresh/maintenance posture.
        self.assertGreater(results["adaptive_ops"].totals()["map_refreshes"],
                           results["conservative"].totals()["map_refreshes"])
        self.assertGreater(
            results["adaptive_ops"].totals()["preventive_maintenance_events"],
            0)

    def test_operator_staffing_sensitivity_changes_wait(self):
        thin = simulate_deployment(
            self.latent, ACCELERATED,
            replace(DeploymentConfig(), operator_delta=-1))
        staffed = simulate_deployment(
            self.latent, ACCELERATED,
            replace(DeploymentConfig(), operator_delta=1))
        self.assertGreaterEqual(
            thin.totals()["operator_wait_min_per_intervention"],
            staffed.totals()["operator_wait_min_per_intervention"])
        self.assertGreater(staffed.totals()["total_cost"],
                           thin.totals()["total_cost"])

    def test_summary_gate_rates_and_intervals(self):
        results = [simulate_deployment(
            generate_latent(self.layout, replication), ADAPTIVE_OPS)
            for replication in range(4)]
        summary = summarize_deployments(results)
        self.assertEqual(summary["deployments"], 4)
        self.assertGreater(summary["scheduled_tasks_total"], 0)
        for gate in ("day30", "day60", "day90", "all_gates"):
            rate = summary[f"gate_{gate}_pass_rate"]
            low, high = summary[f"gate_{gate}_pass_wilson95"]
            self.assertGreaterEqual(rate, 0.0)
            self.assertLessEqual(rate, 1.0)
            self.assertLessEqual(low, rate + 1e-9)
            self.assertGreaterEqual(high, rate - 1e-9)


if __name__ == "__main__":
    unittest.main()
