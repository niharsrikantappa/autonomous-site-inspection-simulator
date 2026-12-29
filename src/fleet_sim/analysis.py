"""Experiment orchestration and statistics for Simulation v2."""
from __future__ import annotations

import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import replace

from .engine import (ADAPTIVE, BASELINE, POLICIES, ShiftResult, SimConfig,
                     generate_scenario, simulate_shift)
from .layouts import all_layouts, get_layout

HEADLINE_SHIFTS_PER_LAYOUT = 36
FLEET_SHIFTS_PER_LAYOUT = 24
SENSITIVITY_SHIFTS_PER_LAYOUT = 18
BASE_SEED = 20261229


def wilson_interval(successes: int, total: int,
                    z: float = 1.959964) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total
                           + z * z / (4 * total * total)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def bootstrap_mean_ci(values: list[float], seed: int = 7,
                      samples: int = 2000) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    means = []
    n = len(values)
    for _ in range(samples):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return (means[int(0.025 * samples)], means[int(0.975 * samples) - 1])


def summarize_shifts(shifts: list[ShiftResult],
                     config: SimConfig = SimConfig()) -> dict:
    """Pool task outcomes while retaining shift-level uncertainty."""
    if not shifts:
        raise ValueError("no shifts to summarize")
    scheduled = sum(shift.scheduled_tasks for shift in shifts)
    completed = sum(shift.completed_tasks for shift in shifts)
    on_time = sum(shift.on_time_tasks for shift in shifts)
    shift_metrics = [shift.metrics(config) for shift in shifts]
    summary: dict[str, object] = {
        "shifts": len(shifts),
        "scheduled_tasks": scheduled,
        "completed_tasks": completed,
        "on_time_tasks": on_time,
        "completion_rate": completed / scheduled,
        "completion_rate_wilson95": wilson_interval(completed, scheduled),
        "sla_rate": on_time / scheduled,
        "sla_rate_wilson95": wilson_interval(on_time, scheduled),
    }
    for key in shift_metrics[0]:
        values = [metric[key] for metric in shift_metrics
                  if math.isfinite(metric[key])]
        summary[key] = statistics.fmean(values)
        summary[f"{key}_shift_bootstrap95"] = bootstrap_mean_ci(
            values, seed=BASE_SEED + len(key))
    # Restore pooled counts overwritten by per-shift metric means above.
    summary["scheduled_tasks"] = scheduled
    summary["completed_tasks"] = completed
    summary["on_time_tasks"] = on_time
    # Pooled intervention burden is more interpretable than averaging ratios.
    summary["interventions_per_task"] = (
        sum(shift.interventions for shift in shifts) / scheduled)
    summary["operator_min_per_completed"] = (
        sum(shift.operator_min for shift in shifts) / completed
        if completed else math.inf)
    return summary


def paired_deltas(baseline: list[ShiftResult], adaptive: list[ShiftResult],
                  config: SimConfig = SimConfig()) -> dict[str, dict]:
    """Adaptive minus baseline on identical layout/seed scenarios."""
    base_by_key = {(s.layout_id, s.seed): s for s in baseline}
    adapt_by_key = {(s.layout_id, s.seed): s for s in adaptive}
    keys = sorted(base_by_key.keys() & adapt_by_key.keys())
    if len(keys) != len(baseline) or len(keys) != len(adaptive):
        raise ValueError("paired shift sets do not match")
    metrics = [
        "completion_rate", "sla_rate", "throughput_per_shift",
        "interventions_per_task", "interventions_per_operating_hour",
        "auto_recovery_rate", "traffic_delay_min", "downtime_min",
        "operator_min_per_completed", "cost_per_completed",
        "collisions", "near_misses",
    ]
    output = {}
    for metric in metrics:
        deltas = [
            adapt_by_key[key].metrics(config)[metric]
            - base_by_key[key].metrics(config)[metric]
            for key in keys
        ]
        output[metric] = {
            "mean_delta": statistics.fmean(deltas),
            "bootstrap95": bootstrap_mean_ci(
                deltas, seed=BASE_SEED + sum(map(ord, metric))),
            "paired_shifts": len(keys),
        }
    return output


def failure_pareto(shifts: list[ShiftResult]) -> list[dict]:
    by_cause: dict[str, Counter] = defaultdict(Counter)
    for shift in shifts:
        for task in shift.tasks:
            for incident in task.incidents:
                row = by_cause[incident.cause]
                row["incidents"] += 1
                row["interventions"] += int(incident.intervention)
                row["recovered"] += int(incident.recovered)
                row["operator_min"] += incident.operator_min
                row["delay_min"] += incident.delay_min
                row["collisions"] += int(incident.collision)
                row["near_misses"] += int(incident.near_miss)
    total_operator = sum(row["operator_min"] for row in by_cause.values())
    rows = []
    for cause, counter in by_cause.items():
        rows.append({
            "cause": cause,
            **dict(counter),
            "operator_min_share": (
                counter["operator_min"] / total_operator
                if total_operator else 0.0),
        })
    return sorted(rows, key=lambda row: row["operator_min"], reverse=True)


def _scenarios(shifts_per_layout: int, seed_offset: int,
               config: SimConfig):
    scenarios = []
    for layout_index, layout in enumerate(all_layouts()):
        for shift_index in range(shifts_per_layout):
            seed = BASE_SEED + seed_offset + layout_index * 100_000 + shift_index
            scenarios.append(generate_scenario(layout, seed, config))
    return scenarios


def run_experiments(config: SimConfig = SimConfig(),
                    headline_shifts: int = HEADLINE_SHIFTS_PER_LAYOUT,
                    fleet_shifts: int = FLEET_SHIFTS_PER_LAYOUT,
                    sensitivity_shifts: int = SENSITIVITY_SHIFTS_PER_LAYOUT,
                    ) -> dict:
    """Run headline, fleet-size, and sensitivity experiments.

    Headline: 3 layouts x 36 paired shifts x 112 tasks, fleet of 3, both
    policies.  That is 24,192 task instances in total and 12,096 scheduled
    tasks per policy.  Fleet and sensitivity sweeps reuse paired scenarios
    within each comparison.
    """
    headline_scenarios = _scenarios(headline_shifts, 0, config)
    headline: dict[str, list[ShiftResult]] = {}
    for policy in (BASELINE, ADAPTIVE):
        headline[policy.name] = [
            simulate_shift(scenario, policy, fleet_size=3, config=config)
            for scenario in headline_scenarios
        ]

    fleet_scenarios = _scenarios(fleet_shifts, 1_000_000, config)
    fleet: dict[str, dict[int, list[ShiftResult]]] = {}
    for policy in (BASELINE, ADAPTIVE):
        fleet[policy.name] = {}
        for fleet_size in (1, 2, 3, 4):
            fleet[policy.name][fleet_size] = [
                simulate_shift(scenario, policy, fleet_size, config)
                for scenario in fleet_scenarios
            ]

    sensitivity_scenarios = _scenarios(sensitivity_shifts, 2_000_000, config)
    sensitivity_specs = {
        "escalation_multiplier": [0.6, 1.0, 1.6],
        "dynamic_density": [0.6, 1.0, 1.5],
        "localization_quality": [0.6, 1.0, 1.6],
    }
    sensitivity: dict[str, dict[str, dict[str, list[ShiftResult]]]] = {}
    for parameter, values in sensitivity_specs.items():
        sensitivity[parameter] = {}
        for value in values:
            varied = replace(config, **{parameter: value})
            sensitivity[parameter][str(value)] = {}
            for policy in (BASELINE, ADAPTIVE):
                sensitivity[parameter][str(value)][policy.name] = [
                    simulate_shift(scenario, policy, 3, varied)
                    for scenario in sensitivity_scenarios
                ]

    by_layout = {}
    for layout in all_layouts():
        by_layout[layout.layout_id] = {}
        for policy_name, shifts in headline.items():
            selected = [s for s in shifts if s.layout_id == layout.layout_id]
            by_layout[layout.layout_id][policy_name] = summarize_shifts(
                selected, config)

    return {
        "config": config,
        "headline": headline,
        "headline_summary": {
            name: summarize_shifts(shifts, config)
            for name, shifts in headline.items()
        },
        "headline_by_layout": by_layout,
        "paired_deltas": paired_deltas(
            headline["baseline"], headline["adaptive"], config),
        "fleet": fleet,
        "fleet_summary": {
            policy: {
                str(size): summarize_shifts(shifts, config)
                for size, shifts in sizes.items()
            }
            for policy, sizes in fleet.items()
        },
        "sensitivity": sensitivity,
        "sensitivity_summary": {
            parameter: {
                value: {
                    policy: summarize_shifts(
                        shifts, replace(config, **{parameter: float(value)}))
                    for policy, shifts in policies.items()
                }
                for value, policies in values.items()
            }
            for parameter, values in sensitivity.items()
        },
        "pareto": {
            name: failure_pareto(shifts)
            for name, shifts in headline.items()
        },
    }
