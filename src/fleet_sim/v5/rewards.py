"""Mission utility used for counterfactual labels and evaluation."""
from __future__ import annotations

DEFAULT_WEIGHTS = {
    "inspection": 12.0, "information_m2": 0.035, "time_min": 0.18,
    "distance_m": 0.018, "wait_min": 0.55, "intervention": 4.0,
    "near_miss": 2.5, "deferral": 0.7, "safety_stop": 1.2,
    "collision": 100.0,
}


def utility_delta(before: dict, after: dict, inspected_before: set,
                  inspected_after: set, priorities: dict,
                  weights: dict | None = None) -> tuple[float, dict]:
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    new_inspections = inspected_after - inspected_before
    priority_weighted = sum(priorities.get(x, 1.0) for x in new_inspections)
    info = max(0.0, after.get("new_area_m2", 0) - before.get("new_area_m2", 0))
    # new_area is finalized only at mission end; during rollouts the caller
    # supplies observed-area delta through _observed_area_m2 when present.
    if "_observed_area_m2" in before and "_observed_area_m2" in after:
        info = max(0.0, after["_observed_area_m2"] - before["_observed_area_m2"])
    parts = {
        "inspection_delta": len(new_inspections),
        "priority_weighted_inspection_delta": priority_weighted,
        "coverage_delta_m2": info,
        "distance_delta_m": after.get("distance_m",0)-before.get("distance_m",0),
        "wait_delta_min": after.get("yield_wait_min",0)-before.get("yield_wait_min",0),
        "intervention_delta": after.get("interventions",0)-before.get("interventions",0),
        "near_miss_delta": after.get("near_misses",0)-before.get("near_misses",0),
        "deferral_delta": after.get("checkpoint_deferrals",0)-before.get("checkpoint_deferrals",0),
        "safety_stop_delta": after.get("safety_stops",0)-before.get("safety_stops",0),
        "collision_delta": after.get("collisions",0)-before.get("collisions",0),
    }
    utility = (
        w["inspection"] * priority_weighted + w["information_m2"] * info
        - w["distance_m"] * parts["distance_delta_m"]
        - w["wait_min"] * parts["wait_delta_min"]
        - w["intervention"] * parts["intervention_delta"]
        - w["near_miss"] * parts["near_miss_delta"]
        - w["deferral"] * parts["deferral_delta"]
        - w["safety_stop"] * parts["safety_stop_delta"]
        - w["collision"] * parts["collision_delta"])
    return float(utility), parts


def mission_utility(metrics: dict, priorities: dict | None = None,
                    weights: dict | None = None) -> float:
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    inspections = metrics.get("checkpoints_inspected", 0)
    return float(
        w["inspection"] * inspections
        + w["information_m2"] * metrics.get("new_area_m2", 0)
        - w["time_min"] * metrics.get("elapsed_minutes", 0)
        - w["distance_m"] * metrics.get("distance_m", 0)
        - w["wait_min"] * metrics.get("yield_wait_min", 0)
        - w["intervention"] * metrics.get("interventions", 0)
        - w["near_miss"] * metrics.get("near_misses", 0)
        - w["deferral"] * metrics.get("checkpoint_deferrals", 0)
        - w["safety_stop"] * metrics.get("safety_stops", 0)
        - w["collision"] * metrics.get("collisions", 0))
