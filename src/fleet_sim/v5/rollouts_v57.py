"""Closed-loop counterfactual data for Simulation V5.7.

States are visited by V5.5/V5.4 (plus exploratory interventions from
V5.5 states); every feasible candidate is continued under V5.5 and
V5.4.  This is the DAgger-style correction to V5.4-V5.6 offline
relabeling of V5.3 states.
"""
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
from .observations import observable_context
from .procedural_layouts import FAMILIES, scenario_for
from .rewards import utility_delta
from .v51 import HybridControllerV51, LearnedControllerV51, filter_actions_v51, mask_wait_stop
from .v53 import (FEATURE_NAMES_V53, FEATURE_SCHEMA_VERSION_V53,
                  encode_action_v53, trajectory_metrics)
from .v54 import LearnedControllerV54, candidate_actions_v54
from .v55 import LearnedControllerV55
from .v57 import V57_REWARD_WEIGHTS

BEHAVIORS_V57 = (
    "learned_v55", "learned_v55", "learned_v54", "learned_v55",
    "exploratory_v55", "learned_v55", "learned_v54", "learned_v55",
    "learned_v55", "exploratory_v55",
)
CONTINUATIONS_V57 = (("learned_v55", 0.65), ("learned_v54", 0.35))
STRESS_TYPES = (None, "high_humans", "localization", "sensor", "blockage", "combined")


def _observed_area(sim) -> float:
    return float(np.sum(sim.belief != 0) * 0.25)


def _snapshot(sim) -> dict:
    metrics = dict(sim.metrics)
    metrics["_observed_area_m2"] = _observed_area(sim)
    return metrics


def _behavior_sim(layout, latent, config, behavior: str, job: dict):
    sim = ExplorationSimulator(layout, latent, POLICIES["learned_mlp"], config)
    if behavior == "learned_v54":
        sim.controller = LearnedControllerV54(
            job.get("v54_checkpoint", "checkpoints/v5_4/best_model.pt"))
    elif behavior == "learned_v57":
        from .v57 import LearnedControllerV57
        sim.controller = LearnedControllerV57(
            job.get("v57_checkpoint", "checkpoints/v5_7/best_model.pt"))
    else:  # learned_v55 and exploratory interventions from V5.5 states
        sim.controller = LearnedControllerV55(
            job.get("v55_checkpoint", "checkpoints/v5_5/best_model.pt"))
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


def generate_mission_examples_v57(job: dict) -> dict:
    """Generate counterfactuals at champion closed-loop states.

    Candidate generation, safety pruning, filtering, and WAIT/STOP
    masking match LearnedControllerV55.  Labels weight V5.5/V5.4
    continuations at 60/180/300 seconds, with full-mission blending on
    a hard subset.  Sampling targets congestion, waiting, coverage
    deficit, and late completion states while retaining regular states.
    """
    start = time.time()
    family = job["family"]
    seed = int(job["seed"])
    split = job["split"]
    mission_minutes = float(job.get("mission_minutes", 90))
    horizon_s = float(job.get("horizon_s", 300))
    max_decisions = int(job.get("max_decisions", 20))
    behavior = job.get("behavior") or BEHAVIORS_V57[seed % len(BEHAVIORS_V57)]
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
    rng = random.Random(seed ^ 0x57A3)
    rows = []
    decision_index = 0
    rollout_count = 0
    total_s = mission_minutes * 60
    next_decision = 60.0
    last_sample_wait = sim.metrics.get("yield_wait_min", 0)
    last_sample_decision_t = None
    previous_sample_action = "NONE"
    while sim.current_time_s < total_s and not sim.finished:
        sim.run_until(min(total_s, sim.current_time_s + 15.0))
        t = sim.current_time_s
        if sim.finished or t >= total_s - horizon_s:
            break
        if decision_index >= max_decisions:
            break
        if t < next_decision or sim.inspection_until is not None:
            continue
        ctx = observable_context(sim, t, sim.controller)
        wait_delta = sim.metrics.get("yield_wait_min", 0) - last_sample_wait
        elapsed_fraction = t / max(1.0, total_s)
        coverage_deficit = max(0.0, 0.95 * elapsed_fraction - ctx["known_fraction"])
        wait_pace = sim.metrics.get("yield_wait_min", 0) / max(1.0, 22.5 * elapsed_fraction) if elapsed_fraction > 0.05 else 0.0
        hard_state = (
            ctx["conflict_ttc"] < 4.0
            or sim.wait_started is not None
            or sim.forced_wait_until > t
            or wait_delta >= 0.75
            or wait_pace > 1.15
            or coverage_deficit > 0.08
            or (elapsed_fraction > 0.65 and len(sim.discovered - sim.inspected) >= 3)
            or sim.pose_uncertainty_m > 0.55
            or len(ctx["tracks"]) >= 2
        )
        # Keep a mixture: all hard states after the minimum spacing, plus
        # regular states so the model does not only see congestion.
        regular_due = t >= next_decision + 75.0
        if not (hard_state or regular_due):
            continue
        actions, pruned = candidate_actions_v54(sim, t, prune_threshold=1.50, far_detour_m=14.0)
        feasible, rejected = filter_actions_v51(sim, actions, t)
        feasible = mask_wait_stop(feasible, ctx, consecutive_waits=0)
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
            f"v57:{environment_id}:{seed}:{decision_index}:{t}:{behavior}".encode()
        ).hexdigest()[:20]
        horizons = (60.0, 180.0, 300.0)
        horizon_weights = (0.25, 0.35, 0.40)
        full_subset = bool(hard_state and decision_index % 6 == 0)
        for action in feasible:
            continuation_returns = []
            horizon_returns = {h: [] for h in horizons}
            parts_by_horizon = {}
            full_returns = []
            collision_any = 0
            terminated_any = 0
            for continuation, continuation_weight in CONTINUATIONS_V57:
                clone = sim.clone()
                clone.policy = POLICIES["learned_mlp"]
                if continuation == "learned_v54":
                    clone.controller = LearnedControllerV54(
                        job.get("v54_checkpoint", "checkpoints/v5_4/best_model.pt"))
                else:
                    clone.controller = LearnedControllerV55(
                        job.get("v55_checkpoint", "checkpoints/v5_5/best_model.pt"))
                _execute(clone, action, t)
                for horizon in horizons:
                    clone.run_until(min(total_s, t + horizon))
                    after = _snapshot(clone)
                    utility, parts = utility_delta(
                        before, after, inspected_before, set(clone.inspected),
                        clone.priority, weights=V57_REWARD_WEIGHTS)
                    utility -= V57_REWARD_WEIGHTS["time_min"] * (horizon / 60.0)
                    # Label-only loop penalties from observable deltas.
                    utility -= V57_REWARD_WEIGHTS["pull_aside"] * max(
                        0, after.get("pull_aside_events", 0)
                        - before.get("pull_aside_events", 0))
                    utility -= V57_REWARD_WEIGHTS["target_switch"] * max(
                        0, after.get("strategy_switches", 0)
                        - before.get("strategy_switches", 0))
                    # Repeated deferral beyond the first is penalized
                    # more than a single tactical deferral.
                    utility -= 0.55 * max(0, parts["deferral_delta"] - 1)
                    horizon_returns[horizon].append(float(utility))
                    parts_by_horizon[horizon] = parts
                    collision_any = max(collision_any,
                                        int(parts["collision_delta"] > 0))
                if full_subset and continuation == "learned_v55":
                    clone.run_until(total_s)
                    after = _snapshot(clone)
                    full_utility, full_parts = utility_delta(
                        before, after, inspected_before, set(clone.inspected),
                        clone.priority, weights=V57_REWARD_WEIGHTS)
                    remaining_min = max(1.0, (total_s - t) / 60.0)
                    full_utility -= V57_REWARD_WEIGHTS["time_min"] * remaining_min
                    # Scale full-mission return to a 300-second-equivalent
                    # rate before blending, preserving ranking signal
                    # without letting mission length dominate the label.
                    full_returns.append(float(full_utility * 5.0 / remaining_min))
                    collision_any = max(collision_any,
                                        int(full_parts["collision_delta"] > 0))
                terminated_any = max(terminated_any, int(clone.finished))
                continuation_returns.append(float(continuation_weight * sum(
                    w * horizon_returns[h][-1]
                    for w, h in zip(horizon_weights, horizons))))
                rollout_count += 1
            utility = float(np.sum(continuation_returns))
            if full_returns:
                utility = 0.85 * utility + 0.15 * float(np.mean(full_returns))
            parts = parts_by_horizon[300.0]
            rows.append({
                "dataset_version": "v5.7-closed-loop-1",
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
                "coverage_deficit": float(coverage_deficit),
                "wait_pace": float(wait_pace),
                "continuation_policies": "learned_v55:0.65,learned_v54:0.35",
                "decision_timestamp_s": t,
                "candidate_action_id": action.action_id,
                "candidate_action_type": action.action_type,
                "feature_vector": encode_action_v53(
                    sim, action, ctx, pruned_count=pruned).tolist(),
                "action_duration_s": action.estimated_duration_s,
                "rollout_horizon_s": 300.0,
                "horizon_return_60s": float(np.mean(horizon_returns[60.0])),
                "horizon_return_180s": float(np.mean(horizon_returns[180.0])),
                "horizon_return_300s": float(np.mean(horizon_returns[300.0])),
                "full_mission_return_scaled": (
                    float(np.mean(full_returns)) if full_returns else None),
                "trajectory_exposure": trajectory_metrics(sim, action, t)["exposure"],
                "pruned_candidates": int(pruned),
                "coverage_delta_m2": parts["coverage_delta_m2"],
                "inspection_delta": parts["inspection_delta"],
                "priority_weighted_inspection_delta": parts["priority_weighted_inspection_delta"],
                "distance_traveled_m": parts["distance_delta_m"],
                "waiting_time_min": parts["wait_delta_min"],
                "operator_interventions": parts["intervention_delta"],
                "near_misses": parts["near_miss_delta"],
                "deferral_delta": parts["deferral_delta"],
                "safety_stop_delta": parts["safety_stop_delta"],
                "collision_occurred": int(collision_any),
                "safety_violation": int(collision_any),
                "mission_terminated": int(terminated_any),
                "rollout_return": float(utility),
                "rollout_count": 2,
                "return_variance": float(np.var([r / w for r, (_, w) in zip(continuation_returns, CONTINUATIONS_V57)])),
                "rejected_candidates": len(rejected),
            })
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
        next_decision = t + rng.uniform(45.0, 90.0)
        if behavior == "exploratory_v55" and feasible and rng.random() < 0.45:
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


def make_jobs_v57(config: dict) -> list[dict]:
    cfg = config["dataset_v57"]
    counts = cfg["missions_by_split"]
    seed_starts = {
        "train": 1070000,
        "validation": 1072000,
        "test": 1073000,
        "ood": 1074000,
    }
    jobs = []
    for split, count in counts.items():
        for i in range(int(count)):
            family = FAMILIES[i % len(FAMILIES)]
            seed = seed_starts[split] + i * 37 + (i % 5)
            # 40% ordinary, 60% stress rotating through failure modes.
            stress = None if i % 5 in (0, 1) else STRESS_TYPES[1 + (i // 5) % 5]
            if split == "ood":
                stress = "combined" if i % 3 == 2 else None
            jobs.append({
                "family": family,
                "seed": seed,
                "split": split,
                "ood": split == "ood",
                "stress": stress,
                "behavior": BEHAVIORS_V57[i % len(BEHAVIORS_V57)],
                "v54_checkpoint": cfg.get("v54_checkpoint", "checkpoints/v5_4/best_model.pt"),
                "v55_checkpoint": cfg.get("v55_checkpoint", "checkpoints/v5_5/best_model.pt"),
                "v57_checkpoint": cfg.get("v57_checkpoint"),
                **cfg.get("mission", {}),
            })
    return jobs


def dataset_manifest_v57(rows: list[dict], jobs: list[dict], runtime_s: float,
                         config: dict) -> dict:
    from collections import Counter
    return {
        "dataset_version": "v5.7-closed-loop-1",
        "feature_schema_version": FEATURE_SCHEMA_VERSION_V53,
        "feature_names": FEATURE_NAMES_V53,
        "reward_weights": V57_REWARD_WEIGHTS,
        "examples": len(rows),
        "decision_groups": len({r["decision_id"] for r in rows}),
        "counterfactual_rollouts": int(sum(r.get("rollout_count",1) for r in rows)),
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
        "hard_state_share": float(np.mean([r.get("hard_state", 0) for r in rows])) if rows else 0.0,
        "mean_coverage_deficit": float(np.mean([r.get("coverage_deficit", 0) for r in rows])) if rows else 0.0,
        "mean_wait_pace": float(np.mean([r.get("wait_pace", 0) for r in rows])) if rows else 0.0,
        "config_hash": hashlib.sha256(
            __import__("json").dumps(config, sort_keys=True).encode()).hexdigest(),
        "split_rule": "environment-disjoint V5.7 seed ranges 1070k/1072k/1073k/1074k; disjoint from validation-selection (1076k) and fresh57/final seeds",
        "label_rule": "states visited by V5.5/V5.4/exploratory-V5.5; continuations V5.5 0.65 + V5.4 0.35; 60/180/300s horizons weighted 0.25/0.35/0.40; full-mission return blended at 15% on hard-state subset",
    }
