"""Paired closed-loop evaluation for V5."""
from __future__ import annotations

import hashlib
import math
import time

import numpy as np

from ..exploration import ExplorationConfig, generate_latent, simulate_layout_mission
from ..layouts import get_layout
from .hybrid_policy import HybridController
from .procedural_layouts import FAMILIES, scenario_for
from .rewards import mission_utility

POLICY_LABELS = ("nearest_wait", "info_reroute", "risk_adaptive", "hybrid", "learned_mlp")


def _run_one(job: dict) -> dict:
    suite = job["suite"]; family = job["family"]; seed = int(job["seed"])
    policy = job["policy"]; mission_minutes = float(job.get("mission_minutes",90))
    if suite == "original_v4":
        layout = get_layout(family)
        latent = generate_latent(family, seed, mission_minutes)
        config = ExplorationConfig(mission_minutes=mission_minutes)
    else:
        layout, latent, config = scenario_for(
            family, seed, ood=(suite=="ood"), stress=job.get("stress"),
            mission_minutes=mission_minutes)
    controller = None
    if policy == "hybrid":
        controller = HybridController()
    elif policy == "learned_mlp":
        from .learned_policy import LearnedController
        controller = LearnedController(job["checkpoint"])
    start = time.time()
    result = simulate_layout_mission(layout, latent, policy, config,
                                     controller=controller)
    metrics = dict(result.metrics)
    metrics.update({
        "suite": suite, "family": family, "seed": seed, "policy": policy,
        "scenario_id": latent.scenario_id,
        "utility": mission_utility(metrics),
        "runtime_s": time.time()-start,
        "decision_log": getattr(controller, "decision_log", []) if policy=="learned_mlp" else [],
        "switch_log": getattr(controller, "switch_log", []) if policy=="hybrid" else [],
    })
    return metrics


def make_evaluation_jobs(config: dict, checkpoint: str,
                         policies=POLICY_LABELS) -> list[dict]:
    ev = config["evaluation"]; jobs=[]
    def add(suite, family, seed, stress=None):
        for policy in policies:
            jobs.append({"suite":suite,"family":family,"seed":seed,
                         "policy":policy,"checkpoint":checkpoint,
                         "stress":stress})
    for family in FAMILIES:
        for i in range(int(ev["original_replications"])):
            add("original_v4", family, 900+i)
        for i in range(int(ev["procedural_per_family"])):
            add("procedural_id", family, 500000+i*31)
        for i in range(int(ev["ood_per_family"])):
            add("ood", family, 600000+i*37)
        for stress in ("high_humans","localization","sensor","blockage","combined"):
            for i in range(int(ev["stress_per_family"])):
                add(f"stress_{stress}", family, 700000+i*41, stress=stress)
    return jobs


def summarize(rows: list[dict]) -> dict:
    rng = np.random.default_rng(20261231)
    summary={}
    keys=["utility","coverage_final","checkpoints_inspected","distance_m",
          "yield_wait_min","near_misses","collisions","interventions",
          "safety_gate_pass","safety_overrides","elapsed_minutes",
          "time_to_first_inspection_min","inference_latency_ms_p95"]
    for suite in sorted({r["suite"] for r in rows}):
        summary[suite]={}
        for policy in POLICY_LABELS:
            selected=[r for r in rows if r["suite"]==suite and r["policy"]==policy]
            if not selected: continue
            entry={"missions":len(selected)}
            for key in keys:
                vals=np.asarray([float(r[key]) for r in selected if r.get(key) is not None],dtype=float)
                if len(vals)==0: continue
                entry[key]=float(np.mean(vals))
                if key in ("utility","distance_m","yield_wait_min","coverage_final"):
                    boots=[np.mean(rng.choice(vals,size=len(vals),replace=True)) for _ in range(1000)]
                    entry[key+"_ci95"]=[float(np.percentile(boots,2.5)),float(np.percentile(boots,97.5))]
            # Wilson interval for collision-free share.
            n=len(selected); p=entry.get("safety_gate_pass",0); z=1.96
            denom=1+z*z/n; center=(p+z*z/(2*n))/denom
            half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
            entry["safety_gate_wilson95"]=[max(0,center-half),min(1,center+half)]
            summary[suite][policy]=entry
    return summary


def paired_deltas(rows: list[dict], baseline: str = "risk_adaptive") -> dict:
    rng=np.random.default_rng(20261232); out={}
    for suite in sorted({r["suite"] for r in rows}):
        base={(r["family"],r["seed"]):r for r in rows if r["suite"]==suite and r["policy"]==baseline}
        out[suite]={}
        for policy in POLICY_LABELS:
            if policy==baseline: continue
            pairs=[(r,base[(r["family"],r["seed"])]) for r in rows
                   if r["suite"]==suite and r["policy"]==policy and (r["family"],r["seed"]) in base]
            if not pairs: continue
            entry={"pairs":len(pairs)}
            for key in ("utility","distance_m","yield_wait_min","coverage_final","checkpoints_inspected","near_misses","collisions"):
                diffs=np.asarray([a[key]-b[key] for a,b in pairs],dtype=float)
                boots=[np.mean(rng.choice(diffs,size=len(diffs),replace=True)) for _ in range(1000)]
                entry[key+"_delta"]=float(np.mean(diffs))
                entry[key+"_delta_ci95"]=[float(np.percentile(boots,2.5)),float(np.percentile(boots,97.5))]
            out[suite][policy]=entry
    return out
