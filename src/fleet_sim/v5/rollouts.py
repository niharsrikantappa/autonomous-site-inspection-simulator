"""Counterfactual rollout dataset generation for V5."""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..exploration import (POLICIES, ExplorationConfig, ExplorationSimulator,
                           generate_latent, generate_latent_for_layout)
from ..layouts import get_layout
from .hybrid_policy import HybridController
from .learned_policy import execute_action
from .observations import (FEATURE_NAMES, FEATURE_SCHEMA_VERSION,
                           candidate_actions, encode_action, observable_context)
from .procedural_layouts import FAMILIES, scenario_for
from .rewards import utility_delta
from .safety import filter_actions

BEHAVIORS = ("nearest_wait", "info_reroute", "risk_adaptive", "hybrid",
             "randomized_heuristic", "exploratory")


def _observed_area(sim) -> float:
    return float(np.sum(sim.belief != 0) * 0.25)


def _snapshot_metrics(sim) -> dict:
    metrics = dict(sim.metrics)
    metrics["_observed_area_m2"] = _observed_area(sim)
    return metrics


def _behavior_sim(layout, latent, config, behavior: str, seed: int):
    rng = random.Random(seed)
    if behavior in POLICIES:
        sim = ExplorationSimulator(layout, latent, POLICIES[behavior], config)
    elif behavior == "hybrid":
        sim = ExplorationSimulator(layout, latent, POLICIES["hybrid"], config)
        sim.controller = HybridController()
    elif behavior == "randomized_heuristic":
        base = POLICIES[rng.choice(("nearest_wait","info_reroute","risk_adaptive"))]
        policy = replace(base, frontier_weight=base.frontier_weight*rng.uniform(.5,1.6),
                         travel_weight=base.travel_weight*rng.uniform(.5,1.6),
                         risk_weight=base.risk_weight*rng.uniform(.5,1.8),
                         wait_before_reroute_s=base.wait_before_reroute_s*rng.uniform(.4,1.8))
        sim = ExplorationSimulator(layout, latent, policy, config)
    else:  # exploratory uses risk safety parameters, random tactical choices
        sim = ExplorationSimulator(layout, latent, POLICIES["risk_adaptive"], config)
    return sim


def generate_mission_examples(job: dict) -> dict:
    """Generate counterfactual examples from one behavior mission."""
    start = time.time()
    family = job["family"]; seed = int(job["seed"]); split = job["split"]
    mission_minutes = float(job.get("mission_minutes", 90))
    horizon_s = float(job.get("horizon_s", 180))
    decision_interval_s = float(job.get("decision_interval_s", 75))
    max_decisions = int(job.get("max_decisions", 14))
    max_candidates = int(job.get("max_candidates", 6))
    behavior = job.get("behavior") or BEHAVIORS[seed % len(BEHAVIORS)]
    if job.get("original_layout"):
        layout = get_layout(family)
        latent = generate_latent(family, seed, mission_minutes)
        config = ExplorationConfig(mission_minutes=mission_minutes,
                                   human_count=int(job.get("human_count",4)),
                                   localization_drift=float(job.get("localization_drift",1)),
                                   sensor_radius_m=float(job.get("sensor_radius_m",4)),
                                   change_cells=int(job.get("change_cells",3)))
        environment_id = f"original-{family}-{seed}"
    else:
        layout, latent, config = scenario_for(
            family, seed, ood=bool(job.get("ood")), stress=job.get("stress"),
            mission_minutes=mission_minutes)
        environment_id = layout.layout_id
    sim = _behavior_sim(layout, latent, config, behavior, seed)
    rng = random.Random(seed ^ 0xBEEF)
    rows = []; decision_index = 0; rollout_count = 0
    next_decision = 120.0
    total_s = mission_minutes * 60
    while sim.current_time_s < total_s and not sim.finished:
        step_to = min(total_s, max(sim.current_time_s + decision_interval_s,
                                   next_decision))
        sim.run_until(step_to)
        t = sim.current_time_s
        if sim.finished or t >= total_s - horizon_s:
            break
        eligible = (t >= next_decision and sim.inspection_until is None
                    and sim.pending_resume_checkpoint is None
                    and decision_index < max_decisions)
        if eligible:
            actions = candidate_actions(sim, t, max_target_actions=max_candidates)
            feasible, rejected = filter_actions(sim, actions, t)
            # Keep a bounded, diverse candidate set.  STOP is retained only
            # occasionally so the model does not learn a trivial stop prior.
            feasible = [a for a in feasible if a.action_type != "STOP" or rng.random() < 0.15]
            feasible = feasible[:max_candidates]
            if len(feasible) >= 2:
                ctx = observable_context(sim, t, sim.controller)
                before = _snapshot_metrics(sim)
                inspected_before = set(sim.inspected)
                decision_id = hashlib.sha256(
                    f"{environment_id}:{seed}:{decision_index}:{t}".encode()).hexdigest()[:20]
                for action in feasible:
                    clone = sim.clone()
                    clone.controller = HybridController()
                    clone.policy = POLICIES["hybrid"]
                    chosen = execute_action(clone, action, t)
                    if chosen is not None:
                        clone._end_yield(t)
                        clone._set_target(chosen, t)
                    clone.run_until(min(total_s, t + horizon_s))
                    after = _snapshot_metrics(clone)
                    utility, parts = utility_delta(
                        before, after, inspected_before, set(clone.inspected),
                        clone.priority)
                    # Penalize unused horizon time consistently; inspection
                    # dwell is productive and already rewarded on completion.
                    utility -= 0.18 * (horizon_s/60)
                    rows.append({
                        "dataset_version": "v5-counterfactual-1",
                        "environment_id": environment_id,
                        "layout_family": family,
                        "scenario_id": latent.scenario_id,
                        "mission_id": f"{environment_id}-{behavior}",
                        "decision_id": decision_id,
                        "simulation_seed": seed,
                        "behavior_policy": behavior,
                        "split": split,
                        "decision_timestamp_s": t,
                        "candidate_action_id": action.action_id,
                        "candidate_action_type": action.action_type,
                        "feature_vector": encode_action(sim, action, ctx).tolist(),
                        "action_duration_s": action.estimated_duration_s,
                        "rollout_horizon_s": horizon_s,
                        "coverage_delta_m2": parts["coverage_delta_m2"],
                        "inspection_delta": parts["inspection_delta"],
                        "priority_weighted_inspection_delta": parts["priority_weighted_inspection_delta"],
                        "distance_traveled_m": parts["distance_delta_m"],
                        "waiting_time_min": parts["wait_delta_min"],
                        "operator_interventions": parts["intervention_delta"],
                        "near_misses": parts["near_miss_delta"],
                        "collision_occurred": int(parts["collision_delta"] > 0),
                        "safety_violation": int(parts["collision_delta"] > 0),
                        "mission_terminated": int(clone.finished),
                        "rollout_return": float(utility),
                        "rollout_count": 1,
                        "return_variance": 0.0,
                    })
                    rollout_count += 1
                decision_index += 1
                next_decision = t + decision_interval_s * rng.uniform(1.0, 1.8)
                if behavior == "exploratory" and feasible and rng.random() < 0.55:
                    action = rng.choice(feasible)
                    chosen = execute_action(sim, action, t)
                    if chosen is not None:
                        sim._set_target(chosen, t)
            else:
                next_decision = t + decision_interval_s
        if decision_index >= max_decisions:
            # Finish behavior mission for mission-level accounting without
            # generating more correlated examples.
            sim.run_until(total_s)
            break
    if not sim.finished:
        sim.run_until(total_s)
    result = sim.finish()
    return {"rows": rows, "environment_id": environment_id,
            "mission_id": f"{environment_id}-{behavior}",
            "behavior": behavior, "split": split,
            "decisions": decision_index, "rollouts": rollout_count,
            "runtime_s": time.time()-start,
            "mission_metrics": {k: result.metrics.get(k) for k in
                                ("coverage_final","checkpoints_inspected",
                                 "distance_m","yield_wait_min","collisions",
                                 "interventions","near_misses")}}


def make_jobs(config: dict) -> list[dict]:
    jobs = []
    counts = config["dataset"]["missions_by_split"]
    seed_starts = {"train": 100000, "validation": 200000, "test": 300000, "ood": 400000}
    for split, count in counts.items():
        for i in range(int(count)):
            family = FAMILIES[i % len(FAMILIES)]
            seed = seed_starts[split] + i * 17 + (hash(family) & 7)
            jobs.append({"family": family, "seed": seed, "split": split,
                         "ood": split == "ood",
                         "behavior": BEHAVIORS[i % len(BEHAVIORS)],
                         **config["dataset"].get("mission", {})})
    return jobs


def write_shard(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")
    except Exception:
        path = path.with_suffix(".jsonl")
        with path.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")


def dataset_manifest(rows: list[dict], jobs: list[dict], runtime_s: float,
                     config: dict) -> dict:
    from collections import Counter
    return {
        "dataset_version": "v5-counterfactual-1",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": FEATURE_NAMES,
        "examples": len(rows),
        "decision_groups": len({r["decision_id"] for r in rows}),
        "counterfactual_rollouts": len(rows),
        "unique_environments": len({r["environment_id"] for r in rows}),
        "unique_missions": len({r["mission_id"] for r in rows}),
        "jobs": len(jobs),
        "splits": dict(Counter(r["split"] for r in rows)),
        "families": dict(Counter(r["layout_family"] for r in rows)),
        "behaviors": dict(Counter(r["behavior_policy"] for r in rows)),
        "actions": dict(Counter(r["candidate_action_type"] for r in rows)),
        "collisions_in_rollouts": int(sum(r["collision_occurred"] for r in rows)),
        "generation_runtime_s": runtime_s,
        "examples_per_second": len(rows)/runtime_s if runtime_s else None,
        "config_hash": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "split_rule": "environment/scenario seed ranges are disjoint by split; all candidates from a decision share one split",
    }
