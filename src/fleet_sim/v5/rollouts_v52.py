"""Targeted iterative counterfactual data for Simulation V5.2."""
from __future__ import annotations

import hashlib
import random
import time
from dataclasses import replace

import numpy as np

from ..exploration import (POLICIES, ExplorationConfig, ExplorationSimulator,
                           generate_latent, generate_latent_for_layout)
from ..layouts import get_layout
from .hybrid_policy import HybridController
from .learned_policy import LearnedController, execute_action
from .observations import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, encode_action, observable_context
from .procedural_layouts import FAMILIES, scenario_for
from .rewards import utility_delta
from .v51 import LearnedControllerV51, filter_actions_v51
from .v52 import (FEATURE_NAMES_V52, FEATURE_SCHEMA_VERSION_V52,
                  V52_REWARD_WEIGHTS, HybridControllerV52,
                  LearnedControllerV52, candidate_actions_v52,
                  encode_action_v52, mask_wait_stop_v52)

BEHAVIORS_V52 = (
    "learned_v51", "learned_v52", "hybrid_v52", "info_reroute",
    "risk_adaptive", "hybrid_v52", "exploratory",
)
STRESS_TYPES = (None, "high_humans", "localization", "sensor", "blockage", "combined")


def _observed_area(sim) -> float:
    return float(np.sum(sim.belief != 0) * 0.25)


def _snapshot(sim) -> dict:
    metrics = dict(sim.metrics)
    metrics["_observed_area_m2"] = _observed_area(sim)
    return metrics


def _behavior_sim(layout, latent, config, behavior: str, job: dict):
    if behavior == "learned_v51":
        sim = ExplorationSimulator(layout, latent, POLICIES["learned_mlp"], config)
        sim.controller = LearnedControllerV51(job.get("v51_checkpoint", "checkpoints/v5_1/best_model.pt"))
    elif behavior == "learned_v52":
        sim = ExplorationSimulator(layout, latent, POLICIES["learned_mlp"], config)
        checkpoint = job.get("v52_checkpoint") or job.get("v51_checkpoint", "checkpoints/v5_1/best_model.pt")
        sim.controller = LearnedControllerV52(checkpoint)
    elif behavior == "hybrid_v52":
        sim = ExplorationSimulator(layout, latent, POLICIES["hybrid"], config)
        sim.controller = HybridControllerV52()
    elif behavior == "hybrid":
        sim = ExplorationSimulator(layout, latent, POLICIES["hybrid"], config)
        sim.controller = HybridController()
    elif behavior == "exploratory":
        sim = ExplorationSimulator(layout, latent, POLICIES["risk_adaptive"], config)
    else:
        sim = ExplorationSimulator(layout, latent, POLICIES[behavior], config)
    return sim


def _execute(sim, action, t: float):
    if action.action_type == "STOP":
        sim.forced_wait_until = t + 30.0
        sim.target = None
        sim.last_failed_decision_s = t
        return None
    if action.action_type == "YIELD":
        sim.forced_wait_until = t + 15.0
        sim.target = None
        sim.last_failed_decision_s = t
        return None
    chosen = execute_action(sim, action, t)
    if chosen is not None:
        sim._end_yield(t)
        sim._set_target(chosen, t)
    return chosen


def generate_mission_examples_v52(job: dict) -> dict:
    """Generate hard-state counterfactuals from one behavior mission.

    Decision states are sampled more densely than V5 and deliberately
    include conflict/waiting states.  Candidate generation, safety
    filtering, and WAIT/STOP masking match LearnedControllerV52.
    """
    start = time.time()
    family = job["family"]
    seed = int(job["seed"])
    split = job["split"]
    mission_minutes = float(job.get("mission_minutes", 90))
    horizon_s = float(job.get("horizon_s", 300))
    max_decisions = int(job.get("max_decisions", 20))
    behavior = job.get("behavior") or BEHAVIORS_V52[seed % len(BEHAVIORS_V52)]
    stress = job.get("stress")
    if job.get("original_layout"):
        layout = get_layout(family)
        latent = generate_latent(family, seed, mission_minutes)
        config = ExplorationConfig(mission_minutes=mission_minutes)
        environment_id = f"original-{family}-{seed}"
    else:
        layout, latent, config = scenario_for(
            family, seed, ood=bool(job.get("ood")), stress=stress,
            mission_minutes=mission_minutes)
        environment_id = layout.layout_id
    sim = _behavior_sim(layout, latent, config, behavior, job)
    rng = random.Random(seed ^ 0x52A2)
    rows = []
    decision_index = 0
    rollout_count = 0
    total_s = mission_minutes * 60
    next_decision = 45.0
    last_sample_wait = sim.metrics.get("yield_wait_min", 0)
    last_sample_decision_t = None
    previous_sample_action = "NONE"
    while sim.current_time_s < total_s and not sim.finished:
        sim.run_until(min(total_s, sim.current_time_s + 10.0))
        t = sim.current_time_s
        if sim.finished or t >= total_s - horizon_s:
            break
        if decision_index >= max_decisions:
            break
        if t < next_decision or sim.inspection_until is not None:
            continue
        ctx = observable_context(sim, t, sim.controller)
        wait_delta = sim.metrics.get("yield_wait_min", 0) - last_sample_wait
        hard_state = (
            ctx["conflict_ttc"] < 4.0
            or sim.wait_started is not None
            or sim.forced_wait_until > t
            or wait_delta >= 0.5
            or sim.pose_uncertainty_m > 0.55
            or len(ctx["tracks"]) >= 2
        )
        # Keep a mixture: all hard states after the minimum spacing, plus
        # regular states so the model does not only see congestion.
        regular_due = t >= next_decision + 60.0
        if not (hard_state or regular_due):
            continue
        actions = candidate_actions_v52(sim, t)
        feasible, rejected = filter_actions_v51(sim, actions, t)
        wait_episode = (t - sim.wait_started) if sim.wait_started is not None else 0.0
        feasible = mask_wait_stop_v52(feasible, ctx, consecutive_waits=0, wait_episode_s=wait_episode)
        if len(feasible) < 2:
            next_decision = t + 30.0
            continue
        ctx["time_since_decision"] = (
            60.0 if last_sample_decision_t is None
            else min(180.0, t - last_sample_decision_t))
        if ctx.get("previous_action") in (None, "NONE"):
            ctx["previous_action"] = previous_sample_action
        before = _snapshot(sim)
        inspected_before = set(sim.inspected)
        decision_id = hashlib.sha256(
            f"v52:{environment_id}:{seed}:{decision_index}:{t}:{behavior}".encode()
        ).hexdigest()[:20]
        for action in feasible:
            clone = sim.clone()
            clone.controller = HybridControllerV52()
            clone.policy = POLICIES["hybrid"]
            _execute(clone, action, t)
            clone.run_until(min(total_s, t + horizon_s))
            after = _snapshot(clone)
            utility, parts = utility_delta(
                before, after, inspected_before, set(clone.inspected),
                clone.priority, weights=V52_REWARD_WEIGHTS)
            utility -= V52_REWARD_WEIGHTS["time_min"] * (horizon_s / 60.0)
            rows.append({
                "dataset_version": "v5.2-counterfactual-1",
                "environment_id": environment_id,
                "layout_family": family,
                "scenario_id": latent.scenario_id,
                "mission_id": f"{environment_id}-{behavior}",
                "decision_id": decision_id,
                "simulation_seed": seed,
                "behavior_policy": behavior,
                "split": split,
                "stress": stress or "none",
                "hard_state": int(hard_state),
                "decision_timestamp_s": t,
                "candidate_action_id": action.action_id,
                "candidate_action_type": action.action_type,
                "feature_vector": encode_action_v52(sim, action, ctx).tolist(),
                "action_duration_s": action.estimated_duration_s,
                "rollout_horizon_s": horizon_s,
                "coverage_delta_m2": parts["coverage_delta_m2"],
                "inspection_delta": parts["inspection_delta"],
                "priority_weighted_inspection_delta": parts["priority_weighted_inspection_delta"],
                "distance_traveled_m": parts["distance_delta_m"],
                "waiting_time_min": parts["wait_delta_min"],
                "operator_interventions": parts["intervention_delta"],
                "near_misses": parts["near_miss_delta"],
                "deferral_delta": parts["deferral_delta"],
                "safety_stop_delta": parts["safety_stop_delta"],
                "collision_occurred": int(parts["collision_delta"] > 0),
                "safety_violation": int(parts["collision_delta"] > 0),
                "mission_terminated": int(clone.finished),
                "rollout_return": float(utility),
                "rollout_count": 1,
                "return_variance": 0.0,
                "rejected_candidates": len(rejected),
            })
            rollout_count += 1
        decision_index += 1
        last_sample_decision_t = t
        # Approximate the behavior policy's tactical action for the next
        # state's previous-action feature.  Learned controllers expose the
        # exact previous action through observable_context.
        if sim.target is not None:
            previous_sample_action = {
                "checkpoint": "INSPECT", "frontier": "EXPLORE",
                "pull_aside": "PULL_ASIDE", "revisit": "REVISIT",
            }.get(sim.target.kind, "REROUTE")
        elif sim.forced_wait_until > t or sim.wait_started is not None:
            previous_sample_action = "WAIT"
        last_sample_wait = sim.metrics.get("yield_wait_min", 0)
        next_decision = t + rng.uniform(35.0, 75.0)
        if behavior == "exploratory" and feasible and rng.random() < 0.65:
            # Bias exploration toward movement/reroute choices; WAIT/STOP
            # remain represented as counterfactual labels.
            movement = [a for a in feasible if a.target is not None]
            action = rng.choice(movement or feasible)
            _execute(sim, action, t)
    if not sim.finished:
        sim.run_until(total_s)
    result = sim.finish()
    return {
        "rows": rows,
        "environment_id": environment_id,
        "mission_id": f"{environment_id}-{behavior}",
        "behavior": behavior,
        "split": split,
        "stress": stress or "none",
        "decisions": decision_index,
        "rollouts": rollout_count,
        "runtime_s": time.time() - start,
        "mission_metrics": {k: result.metrics.get(k) for k in (
            "coverage_final", "checkpoints_inspected", "distance_m",
            "yield_wait_min", "collisions", "interventions", "near_misses")},
    }


def make_jobs_v52(config: dict) -> list[dict]:
    cfg = config["dataset_v52"]
    counts = cfg["missions_by_split"]
    seed_starts = {
        "train": 910000,
        "validation": 920000,
        "test": 930000,
        "ood": 940000,
    }
    jobs = []
    for split, count in counts.items():
        for i in range(int(count)):
            family = FAMILIES[i % len(FAMILIES)]
            seed = seed_starts[split] + i * 37 + (i % 5)
            # Targeted mixture: half ordinary procedural, half stress.
            stress = None if i % 2 == 0 else STRESS_TYPES[1 + (i // 2) % 5]
            if split == "ood":
                stress = None
            jobs.append({
                "family": family,
                "seed": seed,
                "split": split,
                "ood": split == "ood",
                "stress": stress,
                "behavior": BEHAVIORS_V52[i % len(BEHAVIORS_V52)],
                "v51_checkpoint": cfg.get("v51_checkpoint", "checkpoints/v5_1/best_model.pt"),
                "v52_checkpoint": cfg.get("v52_checkpoint"),
                **cfg.get("mission", {}),
            })
    return jobs


def dataset_manifest_v52(rows: list[dict], jobs: list[dict], runtime_s: float,
                         config: dict) -> dict:
    from collections import Counter
    return {
        "dataset_version": "v5.2-counterfactual-1",
        "feature_schema_version": FEATURE_SCHEMA_VERSION_V52,
        "feature_names": FEATURE_NAMES_V52,
        "reward_weights": V52_REWARD_WEIGHTS,
        "examples": len(rows),
        "decision_groups": len({r["decision_id"] for r in rows}),
        "counterfactual_rollouts": len(rows),
        "unique_environments": len({r["environment_id"] for r in rows}),
        "unique_missions": len({r["mission_id"] for r in rows}),
        "jobs": len(jobs),
        "splits": dict(Counter(r["split"] for r in rows)),
        "families": dict(Counter(r["layout_family"] for r in rows)),
        "behaviors": dict(Counter(r["behavior_policy"] for r in rows)),
        "stress": dict(Counter(r.get("stress", "none") for r in rows)),
        "actions": dict(Counter(r["candidate_action_type"] for r in rows)),
        "hard_state_examples": int(sum(r.get("hard_state", 0) for r in rows)),
        "collisions_in_rollouts": int(sum(r["collision_occurred"] for r in rows)),
        "generation_runtime_s": runtime_s,
        "examples_per_second": len(rows) / runtime_s if runtime_s else None,
        "config_hash": hashlib.sha256(
            __import__("json").dumps(config, sort_keys=True).encode()).hexdigest(),
        "split_rule": "V5.2 seed ranges 910k/920k/930k/940k are disjoint from validation-selection and final evaluation seeds",
    }
