#!/usr/bin/env python3
"""Simulation V5.7 CLI: generate, train, validate, evaluate, run, pipeline."""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import yaml

from fleet_sim.exploration import ExplorationConfig, generate_latent, simulate_layout_mission
from fleet_sim.layouts import get_layout
from fleet_sim.v5.hybrid_policy import HybridController
from fleet_sim.v5.learned_policy import LearnedController
from fleet_sim.v5.procedural_layouts import FAMILIES, scenario_for
from fleet_sim.v5.rewards import mission_utility
from fleet_sim.v5.rollouts import write_shard
from fleet_sim.v5.rollouts_v57 import (dataset_manifest_v57,
                                      generate_mission_examples_v57,
                                      make_jobs_v57)
from fleet_sim.v5.training import load_dataset, train_model, train_non_neural
from fleet_sim.v5.training_v55 import relabel_rows as relabel_rows_v55
from fleet_sim.v5.training_v57 import train_ensemble_v57
from fleet_sim.v5.v51 import HybridControllerV51, LearnedControllerV51
from fleet_sim.v5.v52 import LearnedControllerV52
from fleet_sim.v5.v53 import LearnedControllerV53
from fleet_sim.v5.v54 import LearnedControllerV54
from fleet_sim.v5.v55 import LearnedControllerV55
from fleet_sim.v5.v56 import LearnedControllerV56
from fleet_sim.v5.v57 import LearnedControllerV57, kpi_gate_table

POLICIES_V57 = (
    "nearest_wait", "info_reroute", "risk_adaptive",
    "hybrid_v51", "learned_v51", "learned_v52", "learned_v53",
    "learned_v54", "learned_v55", "learned_v56", "learned_v57",
)
LABELS = {
    "nearest_wait": "Nearest + wait",
    "info_reroute": "Max info + reroute",
    "risk_adaptive": "Risk-aware",
    "hybrid_v51": "Hybrid V5.1",
    "learned_v51": "Learned V5.1",
    "learned_v52": "Learned V5.2",
    "learned_v53": "Learned V5.3", "learned_v54": "Learned V5.4",
    "learned_v55": "Learned V5.5", "learned_v56": "Learned V5.6",
    "learned_v57": "Learned V5.7",
}
COLORS = {
    "nearest_wait": "#4C78A8", "info_reroute": "#F58518",
    "risk_adaptive": "#54A24B", "hybrid_v51": "#9D755D", "hybrid_v52": "#B279A2",
    "learned_v51": "#72B7B2", "learned_v52": "#E45756",
    "learned_v53": "#4E79A7", "learned_v54": "#2CA02C",
    "learned_v55": "#9467BD", "learned_v56": "#7F7F7F",
    "learned_v57": "#D62728",
}
FIELDS = [
    "suite", "family", "seed", "policy", "scenario_id", "utility",
    "coverage_final", "checkpoints_total", "checkpoints_inspected",
    "distance_m", "yield_wait_min", "near_misses", "collisions",
    "human_collisions", "static_collisions", "interventions",
    "safety_gate_pass", "safety_overrides", "unsafe_actions_proposed",
    "unsafe_actions_rejected", "model_fallbacks", "uncertainty_fallbacks", "ood_fallbacks",
    "pruned_candidates", "ensemble_disagreement_mean", "learned_decisions",
    "strategy_switches", "pull_aside_events", "checkpoint_deferrals",
    "safety_stops", "decision_outcomes_wait", "decision_outcomes_reroute",
    "decision_outcomes_defer", "elapsed_minutes",
    "time_to_first_inspection_min", "inference_latency_ms_mean",
    "inference_latency_ms_p95", "runtime_s",
]


def load_config(path):
    return yaml.safe_load(Path(path).read_text())


def generate(config, output_dir: Path, resume=True):
    """Generate closed-loop V5.5/V5.4 counterfactual shards (resumable)."""
    jobs = make_jobs_v57(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_size = int(config["dataset_v57"].get("shard_missions", 6))
    chunks = [jobs[i:i + shard_size] for i in range(0, len(jobs), shard_size)]
    rows, metas, start = [], [], time.time()
    workers = int(config["dataset_v57"].get("workers", 3))
    for chunk_index, chunk in enumerate(chunks):
        shard_path = output_dir / f"shard-{chunk_index:03d}.parquet"
        meta_path = output_dir / f"shard-{chunk_index:03d}.meta.json"
        if resume and shard_path.exists() and meta_path.exists():
            chunk_rows = load_dataset(shard_path)
            chunk_metas = json.loads(meta_path.read_text())
            print(f"resume generation shard {chunk_index}: {len(chunk_rows)} rows", flush=True)
        else:
            chunk_rows, chunk_metas = [], []
            with ProcessPoolExecutor(max_workers=workers,
                                     mp_context=mp.get_context("spawn")) as pool:
                futures = [pool.submit(generate_mission_examples_v57, job) for job in chunk]
                for future in as_completed(futures):
                    result = future.result()
                    chunk_rows.extend(result.pop("rows"))
                    chunk_metas.append(result)
            write_shard(chunk_rows, shard_path)
            meta_path.write_text(json.dumps(chunk_metas, indent=2))
            print(f"generation shard {chunk_index}/{len(chunks)-1}: "
                  f"{len(rows)+len(chunk_rows)} rows {time.time()-start:.1f}s", flush=True)
        rows.extend(chunk_rows); metas.extend(chunk_metas)
    manifest = dataset_manifest_v57(rows, jobs, time.time() - start, config)
    manifest["missions_meta"] = metas
    out = ROOT / "results/v5_7/dataset-manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2))
    return rows, manifest


def train(config, new_rows, checkpoint: Path, seed_offset: int = 0,
          output_name: str = "training.json",
          wait_penalty: float | None = None,
          ranking_weight: float | None = None,
          learning_rate: float | None = None,
          method: str | None = None,
          controller_updates: dict | None = None,
          epochs: int | None = None,
          learning_rate_override: float | None = None,
          freeze_override: str | None = None,
          anchor_weight: float | None = None,
          hard_weight: float | None = None,
          replay_weight: float | None = None,
          ranking_weight_override: float | None = None):
    tc = config["training_v57"]
    rows = []
    for row in new_rows:
        if row["split"] in ("train", "validation", "test"):
            r = dict(row); r["sample_weight"] = 1.0
            r["source_dataset"] = "v5.7-closed-loop"; rows.append(r)
    replay_w = float(tc.get("replay_weight", 0.0)
                     if replay_weight is None else replay_weight)
    replay_rows = []
    if replay_w > 0:
        # Predefined ablation only: low-weight V5.3 train-split replay,
        # relabeled to V5.5 totals. Validation/test remain purely
        # closed-loop V5.7 so early stopping and reporting do not leak
        # the offline state distribution into model selection metrics.
        for row in relabel_rows_v55(
                load_dataset(ROOT / "datasets/v5_3/shards")):
            if row["split"] != "train":
                continue
            r = dict(row)
            r["sample_weight"] = replay_w
            r["source_dataset"] = "v5.3-replay-v55-labels"
            replay_rows.append(r)
        rows.extend(replay_rows)
    controller = dict(tc.get("controller", {}))
    if wait_penalty is not None: controller["wait_penalty"] = wait_penalty
    label_updates = {}
    if controller_updates:
        controller_updates = dict(controller_updates)
        for key in ("distance_extra", "deferral_extra", "wait_extra",
                    "inspection_extra", "coverage_extra"):
            if key in controller_updates:
                label_updates[key] = controller_updates.pop(key)
        controller.update(controller_updates)
    result = train_ensemble_v57(
        rows, checkpoint, ROOT / "checkpoints/v5_5/best_model.pt",
        learning_rate=float(learning_rate_override or learning_rate or tc["learning_rate"]),
        epochs=int(epochs or tc["epochs"]),
        ranking_weight=float(ranking_weight_override or ranking_weight or tc["ranking_weight"]),
        seed=int(tc["seed"]) + seed_offset, controller=controller,
        freeze=freeze_override or method or tc.get("freeze", "first_last"),
        anchor_weight=float(tc.get("anchor_weight", 0.0) if anchor_weight is None else anchor_weight),
        hard_weight=float(tc.get("hard_weight", 1.0) if hard_weight is None else hard_weight),
        distance_extra=label_updates.get("distance_extra"),
        deferral_extra=label_updates.get("deferral_extra"),
        wait_extra=label_updates.get("wait_extra"),
        inspection_extra=label_updates.get("inspection_extra"),
        coverage_extra=label_updates.get("coverage_extra"))
    result["non_neural"] = {}
    result["training_mixture"] = {
        "closed_loop_train_rows": sum(1 for r in rows if r["split"] == "train" and r.get("source_dataset") != "v5.3-replay-v55-labels"),
        "replay_train_rows": len(replay_rows),
        "replay_weight": replay_w,
        "validation_source": "V5.7 closed-loop validation split",
        "test_source": "V5.7 closed-loop test split",
    }
    out = ROOT / "results/v5_7" / output_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    return result


def _run_one(job: dict) -> dict:
    suite, family, seed, policy = job["suite"], job["family"], int(job["seed"]), job["policy"]
    mission_minutes = float(job.get("mission_minutes", 90))
    if suite.endswith("original_v4"):
        layout = get_layout(family)
        latent = generate_latent(family, seed, mission_minutes)
        config = ExplorationConfig(mission_minutes=mission_minutes)
    else:
        layout, latent, config = scenario_for(
            family, seed, ood=bool(job.get("ood")), stress=job.get("stress"),
            mission_minutes=mission_minutes)
    controller = None
    sim_policy = policy
    if policy == "hybrid_v51":
        controller = HybridControllerV51(); sim_policy = "hybrid"
    elif policy == "learned_v51":
        controller = LearnedControllerV51(job["v51_checkpoint"]); sim_policy = "learned_mlp"
    elif policy == "learned_v52":
        controller = LearnedControllerV52(job["v52_checkpoint"]); sim_policy = "learned_mlp"
    elif policy == "learned_v53":
        controller = LearnedControllerV53(job["v53_checkpoint"]); sim_policy = "learned_mlp"
    elif policy == "learned_v54":
        controller = LearnedControllerV54(job["v54_checkpoint"]); sim_policy = "learned_mlp"
    elif policy == "learned_v55":
        controller = LearnedControllerV55(job["v55_checkpoint"]); sim_policy = "learned_mlp"
    elif policy == "learned_v56":
        controller = LearnedControllerV56(job["v56_checkpoint"]); sim_policy = "learned_mlp"
    elif policy == "learned_v57":
        controller = LearnedControllerV57(job["checkpoint"]); sim_policy = "learned_mlp"
    start = time.time()
    result = simulate_layout_mission(layout, latent, sim_policy, config,
                                     controller=controller)
    metrics = dict(result.metrics)
    metrics.setdefault("model_fallbacks", 0)
    metrics.setdefault("uncertainty_fallbacks", 0)
    metrics.setdefault("ood_fallbacks", 0)
    metrics.setdefault("pruned_candidates", 0)
    metrics.setdefault("ensemble_disagreement_mean", 0.0)
    metrics.update({
        "suite": suite, "family": family, "seed": seed, "policy": policy,
        "scenario_id": latent.scenario_id,
        "utility": mission_utility(metrics),
        "runtime_s": time.time() - start,
        "decision_log": getattr(controller, "decision_log", []) if policy.startswith("learned") else [],
        "switch_log": getattr(controller, "switch_log", []) if policy.startswith("hybrid") else [],
    })
    return metrics


def make_jobs(config, checkpoint: str, mode: str,
              policies=POLICIES_V57) -> list[dict]:
    ev = config["evaluation_v57"]
    jobs = []

    def add(suite, family, seed, stress=None, ood=False):
        for policy in policies:
            jobs.append({
                "suite": suite, "family": family, "seed": seed,
                "policy": policy, "checkpoint": checkpoint,
                "v51_checkpoint": str(ROOT / "checkpoints/v5_1/best_model.pt"),
                "v52_checkpoint": str(ROOT / "checkpoints/v5_2/best_model.pt"),
                "v53_checkpoint": str(ROOT / "checkpoints/v5_3/best_model.pt"),
                "v54_checkpoint": str(ROOT / "checkpoints/v5_4/best_model.pt"),
                "v55_checkpoint": str(ROOT / "checkpoints/v5_5/best_model.pt"),
                "v56_checkpoint": str(ROOT / "checkpoints/v5_6/best_model.pt"),
                "stress": stress, "ood": ood})

    if mode.startswith(("validation", "confirmation")):
        # Confirmation uses a second disjoint seed block and is only for
        # resolving a near-tie between predefined variants. It is not a
        # final suite and no checkpoint is trained on it.
        base = 1077000 if mode.startswith("confirmation") else 1076000
        prefix = "confirmation" if mode.startswith("confirmation") else "validation"
        for family in FAMILIES:
            for i in range(int(ev["validation_procedural_per_family"])):
                add(f"{prefix}_procedural", family, base + i * 31)
            for stress in ("high_humans", "localization", "sensor", "blockage", "combined"):
                for i in range(int(ev["validation_stress_per_family"])):
                    add(f"{prefix}_stress_{stress}", family,
                        base + 100 + i * 41, stress=stress)
            for i in range(int(ev.get("validation_ood_per_family", 3))):
                add(f"{prefix}_ood", family, base + 200 + i * 37, ood=True)
        return jobs

    # Final mode reuses the V5.5 core 144 suites for paired KPI
    # comparison and adds fresh V5.7 suites. Selection uses validation.
    for family in FAMILIES:
        for i in range(int(ev["final_original_replications"])):
            add("original_v4", family, 900 + i)
            add("fresh_original_v4", family, 1040000 + i)
        for i in range(int(ev["final_procedural_per_family"])):
            add("procedural_id", family, 500000 + i * 31)
            add("fresh_procedural_id", family, 1041000 + i * 31)
        for i in range(int(ev["final_ood_per_family"])):
            add("ood", family, 600000 + i * 37, ood=True)
            add("fresh_ood", family, 1042000 + i * 37, ood=True)
        for stress in ("high_humans", "localization", "sensor", "blockage", "combined"):
            for i in range(int(ev["final_stress_per_family"])):
                add(f"stress_{stress}", family, 700000 + i * 41, stress=stress)
                add(f"fresh_stress_{stress}", family, 1043000 + i * 41, stress=stress)
        # Fresh V5.7 suites, disjoint from selection and prior final seeds.
        for i in range(int(ev["final_procedural_per_family"])):
            add("fresh57_procedural_id", family, 1078000 + i * 31)
        for i in range(int(ev["final_ood_per_family"])):
            add("fresh57_ood", family, 1079000 + i * 37, ood=True)
        for i in range(int(ev["final_stress_per_family"])):
            add("fresh57_stress_combined", family, 1080000 + i * 41,
                stress="combined")
    return jobs


def summarize(rows: list[dict]) -> dict:
    rng = np.random.default_rng(20270105)
    summary = {}
    keys = ["utility", "coverage_final", "checkpoints_inspected", "distance_m",
            "yield_wait_min", "near_misses", "collisions", "interventions",
            "safety_gate_pass", "safety_overrides", "unsafe_actions_proposed",
            "model_fallbacks", "uncertainty_fallbacks", "ood_fallbacks", "pruned_candidates",
            "ensemble_disagreement_mean", "elapsed_minutes",
            "time_to_first_inspection_min", "inference_latency_ms_mean",
            "inference_latency_ms_p95", "pull_aside_events",
            "checkpoint_deferrals", "safety_stops"]
    for suite in sorted({r["suite"] for r in rows}):
        summary[suite] = {}
        for policy in POLICIES_V57:
            selected = [r for r in rows if r["suite"] == suite and r["policy"] == policy]
            if not selected:
                continue
            entry = {"missions": len(selected)}
            for key in keys:
                vals = np.asarray([float(r[key]) for r in selected
                                   if r.get(key) is not None], dtype=float)
                if len(vals) == 0:
                    continue
                entry[key] = float(np.mean(vals))
                if key in ("utility", "distance_m", "yield_wait_min", "coverage_final"):
                    boots = [np.mean(rng.choice(vals, size=len(vals), replace=True))
                             for _ in range(1000)]
                    entry[key + "_ci95"] = [float(np.percentile(boots, 2.5)),
                                            float(np.percentile(boots, 97.5))]
            n = len(selected)
            p = entry.get("safety_gate_pass", 0)
            z = 1.96
            denom = 1 + z * z / n
            center = (p + z * z / (2 * n)) / denom
            half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
            entry["safety_gate_wilson95"] = [max(0, center - half), min(1, center + half)]
            summary[suite][policy] = entry
    return summary


def paired_deltas(rows: list[dict], baseline: str) -> dict:
    rng = np.random.default_rng(20270106)
    out = {}
    for suite in sorted({r["suite"] for r in rows}):
        base = {(r["family"], r["seed"]): r for r in rows
                if r["suite"] == suite and r["policy"] == baseline}
        out[suite] = {}
        for policy in POLICIES_V57:
            if policy == baseline:
                continue
            pairs = [(r, base[(r["family"], r["seed"])]) for r in rows
                     if r["suite"] == suite and r["policy"] == policy
                     and (r["family"], r["seed"]) in base]
            if not pairs:
                continue
            entry = {"pairs": len(pairs)}
            for key in ("utility", "distance_m", "yield_wait_min",
                        "coverage_final", "checkpoints_inspected",
                        "near_misses", "collisions", "interventions"):
                diffs = np.asarray([a[key] - b[key] for a, b in pairs], dtype=float)
                boots = [np.mean(rng.choice(diffs, size=len(diffs), replace=True))
                         for _ in range(1000)]
                entry[key + "_delta"] = float(np.mean(diffs))
                entry[key + "_delta_ci95"] = [float(np.percentile(boots, 2.5)),
                                              float(np.percentile(boots, 97.5))]
            out[suite][policy] = entry
    return out


def _reused_v56_core_rows():
    """V5.6 core rows for unchanged policies (deterministic simulator);
    V5.7 and fresh57 suites are run live. Fresh56 rows are excluded so
    the KPI benchmark remains exactly the 144 paired core missions."""
    path = ROOT / "results/v5_6/final-evaluation-missions.csv"
    rows = []
    with path.open() as handle:
        for row in csv.DictReader(handle):
            out = dict(row)
            for key, value in out.items():
                if key in ("suite", "family", "policy", "scenario_id"):
                    continue
                try:
                    out[key] = float(value)
                except (TypeError, ValueError):
                    out[key] = 0.0
            if out["suite"].startswith("fresh56"):
                continue
            out["seed"] = int(out["seed"])
            out["decision_log"] = []
            out["switch_log"] = []
            rows.append(out)
    return rows


def evaluate(config, checkpoint: Path, mode: str, policies=POLICIES_V57,
             resume=True):
    jobs = make_jobs(config, str(checkpoint), mode, policies=policies)
    reused_rows = []
    if mode == "final" and set(policies) == set(POLICIES_V57):
        jobs = [j for j in jobs
                if j["policy"] == "learned_v57"
                or j["suite"].startswith("fresh57")]
        reused_rows = _reused_v56_core_rows()
    workers = int(config["evaluation_v57"].get("workers", 3))
    rows, start = [], time.time()
    shard_dir = ROOT / f"results/v5_7/{mode}-evaluation-shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    chunks = [jobs[i:i + 25] for i in range(0, len(jobs), 25)]
    for chunk_index, chunk in enumerate(chunks):
        shard_path = shard_dir / f"shard-{chunk_index:03d}.json"
        if resume and shard_path.exists():
            chunk_rows = json.loads(shard_path.read_text())
            print(f"resume {mode} evaluation shard {chunk_index}: {len(chunk_rows)} missions", flush=True)
        else:
            chunk_rows = []
            with ProcessPoolExecutor(max_workers=workers,
                                     mp_context=mp.get_context("spawn")) as pool:
                futures = [pool.submit(_run_one, job) for job in chunk]
                for future in as_completed(futures):
                    chunk_rows.append(future.result())
            shard_path.write_text(json.dumps(chunk_rows))
            print(f"{mode} evaluation shard {chunk_index}/{len(chunks)-1}: "
                  f"{len(rows)+len(chunk_rows)}/{len(jobs)} {time.time()-start:.1f}s", flush=True)
        rows.extend(chunk_rows)
    rows = rows + reused_rows
    summary = summarize(rows)
    suite = ("procedural_id" if "procedural_id" in summary else
             next(s for s in summary if s.endswith("_procedural")))
    heuristic = [p for p in summary[suite] if not p.startswith("learned")]
    strongest = (max(heuristic, key=lambda p: summary[suite][p]["utility"])
                 if heuristic else "learned_v51")
    payload = {
        "summary": summary,
        "strongest_heuristic": strongest,
        "paired_vs_strongest": paired_deltas(rows, strongest),
        "paired_vs_learned_v51": paired_deltas(rows, "learned_v51"),
        "paired_vs_hybrid_v51": paired_deltas(rows, "hybrid_v51"),
        "paired_vs_learned_v52": paired_deltas(rows, "learned_v52"),
        "paired_vs_learned_v53": paired_deltas(rows, "learned_v53"),
        "paired_vs_learned_v54": paired_deltas(rows, "learned_v54"),
        "paired_vs_learned_v55": paired_deltas(rows, "learned_v55"),
        "paired_vs_learned_v56": paired_deltas(rows, "learned_v56"),
        "evaluation_runtime_s": time.time() - start,
        "missions": len(rows),
        "mode": mode,
        "checkpoint": str(checkpoint),
    }
    out_dir = ROOT / "results/v5_7"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{mode}-evaluation.json").write_text(json.dumps(payload, indent=2))
    with (out_dir / f"{mode}-evaluation-missions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r["suite"], r["family"], r["seed"], r["policy"])):
            writer.writerow({k: row.get(k) for k in FIELDS})
    failures = sorted([r for r in rows if r["policy"] == "learned_v57"],
                      key=lambda r: r["utility"])[:20]
    failure_rows = []
    for r in failures:
        item = {k: r.get(k) for k in FIELDS}
        log = r.get("decision_log") or []
        item["decision_log_entries"] = len(log)
        item["decision_log_tail"] = log[-50:]
        failure_rows.append(item)
    (out_dir / f"{mode}-failure-analysis.json").write_text(
        json.dumps(failure_rows, indent=2))
    return payload, rows


def visuals(summary, training, manifest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    media = ROOT / "media/v5_7"
    media.mkdir(parents=True, exist_ok=True)
    paths = []
    suite = "procedural_id" if "procedural_id" in summary else next(iter(summary))
    policies = [p for p in POLICIES_V57 if p in summary[suite]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, key, title in zip(
            axes, ["utility", "distance_m", "yield_wait_min"],
            ["Mission utility", "Distance (m)", "Yield wait (min)"]):
        vals = [summary[suite][p][key] for p in policies]
        ax.bar([LABELS[p] for p in policies], vals,
               color=[COLORS[p] for p in policies])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35)
        for label in ax.get_xticklabels():
            label.set_ha("right")
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("Simulation V5.7 held-out procedural comparison")
    fig.tight_layout()
    p = media / "policy-comparison.png"
    fig.savefig(p, dpi=170)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for policy in policies:
        e = summary[suite][policy]
        ax.scatter(e["distance_m"], e["yield_wait_min"], s=140,
                   color=COLORS[policy], label=LABELS[policy])
        offsets = {"learned_v54": (5, -14, "left"),
                   "learned_v57": (-5, 8, "right"),
                   "learned_v55": (5, 8, "left"),
                   "nearest_wait": (5, -14, "left")}
        dx, dy, ha = offsets.get(
            policy, (-5, 5, "right") if e["distance_m"] > 700
            else (5, 5, "left"))
        ax.annotate(LABELS[policy], (e["distance_m"], e["yield_wait_min"]),
                    xytext=(dx, dy), textcoords="offset points", ha=ha)
    ax.set_xlabel("Mean distance travelled (m)")
    ax.set_ylabel("Mean yield wait (min)")
    ax.set_title("Distance / wait frontier (lower-left is better)")
    ax.grid(alpha=.25)
    fig.tight_layout()
    p = media / "distance-wait-frontier.png"
    fig.savefig(p, dpi=170)
    plt.close(fig)
    paths.append(p)

    suites = [s for s in summary if not s.startswith("validation")]
    fig, ax = plt.subplots(figsize=(14, 5.5))
    x = np.arange(len(suites))
    width = 0.11
    for i, policy in enumerate(policies):
        vals = [summary[s].get(policy, {}).get("utility", np.nan) for s in suites]
        ax.bar(x + (i - len(policies) / 2) * width, vals, width=width,
               color=COLORS[policy], label=LABELS[policy])
    ax.set_xticks(x, suites, rotation=35, ha="right")
    ax.set_ylabel("Mean mission utility")
    ax.set_title("V5.7 generalization, fresh suites, and stress")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.42))
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    p = media / "generalization.png"
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)

    history = training.get("history", [])
    if history:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot([h["epoch"] for h in history],
                [h["train_loss"] for h in history], label="Train loss")
        ax2 = ax.twinx()
        ax2.plot([h["epoch"] for h in history],
                 [h["validation_mse"] for h in history], color="#E45756",
                 label="Validation MSE")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Train loss")
        ax2.set_ylabel("Validation MSE")
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, loc="center right")
        ax.set_title("V5.7 training (best epoch selected by validation)")
        fig.tight_layout()
        p = media / "training-curves.png"
        fig.savefig(p, dpi=170)
        plt.close(fig)
        paths.append(p)

    rows = ""
    for s in suites:
        for policy in policies:
            e = summary[s].get(policy)
            if not e:
                continue
            rows += (f"<tr><td>{s}</td><td>{LABELS[policy]}</td><td>{e['missions']}</td>"
                     f"<td>{e['utility']:.1f}</td><td>{e['coverage_final']:.1%}</td>"
                     f"<td>{e['checkpoints_inspected']:.1f}</td><td>{e['distance_m']:.0f}</td>"
                     f"<td>{e['yield_wait_min']:.1f}</td><td>{e['near_misses']:.2f}</td><td>{e['collisions']:.3f}</td>"
                     f"<td>{e['safety_gate_pass']:.1%}</td></tr>")
    images = "".join(
        f'<figure><img src="media/v5_7/{p.name}" alt="{p.stem}"><figcaption>{p.stem}</figcaption></figure>'
        for p in paths)
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Simulation V5.7 Autonomy Console</title>
<style>body{{font-family:system-ui;margin:2rem;max-width:1200px}}img{{max-width:100%}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:.35rem}}</style>
</head><body><h1>Simulation V5.7 Closed-Loop KPI Recovery</h1>
<p>Targeted counterfactual examples: {manifest.get('examples', 0):,}. Safety is a hard gate;
zero observed collisions is not proof of zero risk.</p>
<p><strong>Result:</strong> see the experiment report KPI gate table
for the 144 paired core missions. V5.4/V5.5 remain champions unless
all gates pass.</p>{images}
<table><thead><tr><th>Suite</th><th>Policy</th><th>Missions</th><th>Utility</th>
<th>Coverage</th><th>Inspected</th><th>Distance</th><th>Wait</th><th>Near misses</th><th>Collisions</th>
<th>Safety pass</th></tr></thead><tbody>{rows}</tbody></table></body></html>"""
    (ROOT / "dashboard_v5_7.html").write_text(html)

    try:
        from matplotlib.backends.backend_pdf import PdfPages
        pdf = ROOT / "Autonomous_Site_Inspection_Deployment_Simulator_v5_7.pdf"
        with PdfPages(pdf) as pages:
            fig, ax = plt.subplots(figsize=(11, 8.5))
            ax.axis("off")
            e = summary[suite].get("learned_v57", {})
            text = (
                "Simulation V5.7 Closed-Loop KPI Recovery\n\n"
                f"Targeted examples: {manifest.get('examples', 0):,}\n"
                f"Held-out procedural utility: {e.get('utility', float('nan')):.1f}\n"
                f"Coverage: {e.get('coverage_final', 0):.1%}  "
                f"Inspected: {e.get('checkpoints_inspected', 0):.1f}\n"
                f"Distance: {e.get('distance_m', 0):.0f} m  "
                f"Wait: {e.get('yield_wait_min', 0):.1f} min\n"
                f"Near misses/mission: {e.get('near_misses', 0):.2f}  "
                f"Collisions/mission: {e.get('collisions', 0):.3f}\n\n"
                "See experiment report for KPI gates.\n"
                "See experiment report for the gate table.\n\n"
                "Safety remains a hard gate. Simulation results do not establish field readiness.")
            ax.text(0.05, 0.95, text, va="top", fontsize=15)
            pages.savefig(fig)
            plt.close(fig)
            for path in paths:
                fig, ax = plt.subplots(figsize=(11, 8.5))
                ax.axis("off")
                ax.imshow(plt.imread(path))
                pages.savefig(fig)
                plt.close(fig)
    except Exception as exc:
        print(f"PDF generation skipped: {exc}")
    return paths



def select_variant(config, rows):
    """Predefined variants, larger disjoint validation, KPI margins.

    90 missions/policy: 36 procedural, 45 stress, 9 OOD. Champions
    V5.4/V5.5 run once paired; each predefined V5.7 variant runs only
    itself. Score rewards utility/wait/coverage and heavily penalizes
    collisions, near-miss regression, deferrals, fallback load, and
    shortfalls versus the best champion on each KPI, with margins so
    selection does not choose a knife-edge frontier trade.
    """
    base_ctrl = {"wait_penalty": 0.85, "prune_threshold": 1.50,
                 "exposure_penalty": 0.22, "uncertainty_threshold": 3.00,
                 "fallback_z": 50.0, "hysteresis": 0.70,
                 "distance_penalty": 0.034, "defer_penalty": 1.00,
                 "deferral_budget": 10, "far_detour_m": 14.0,
                 "coverage_bonus": 0.15, "info_bonus": 0.003,
                 "expected_wait_penalty": 1.00,
                 "adaptive_hysteresis": 1.0,
                 "congestion_budget_bonus": 4, "late_budget_cap": 4}
    def variant(ctrl_updates=None, **train_kw):
        c = dict(base_ctrl); c.update(ctrl_updates or {})
        # Label deltas travel inside controller_updates for train().
        for key in ("distance_extra", "deferral_extra", "wait_extra",
                    "inspection_extra", "coverage_extra"):
            if key in train_kw:
                c[key] = train_kw.pop(key)
        return {"controller_updates": c, **train_kw}
    variants = [
        ("closed_base", variant(), "validation-closed_base"),
        ("closed_calm", variant(learning_rate_override=0.00010,
                                anchor_weight=0.010, hard_weight=1.20),
         "validation-closed_calm"),
        ("closed_last", variant(learning_rate_override=0.00025,
                                freeze_override="last_only",
                                anchor_weight=0.002),
         "validation-closed_last"),
        ("closed_replay", variant(replay_weight=0.15),
         "validation-closed_replay"),
        ("closed_wait", variant({"expected_wait_penalty": 1.20,
                                 "hysteresis": 0.65}, wait_extra=0.25),
         "validation-closed_wait"),
        ("closed_coverage", variant(
            {"coverage_bonus": 0.30, "info_bonus": 0.006,
             "distance_penalty": 0.030},
            inspection_extra=0.50, coverage_extra=0.004),
         "validation-closed_coverage"),
        ("closed_distance", variant({"distance_penalty": 0.040},
                                    distance_extra=0.008),
         "validation-closed_distance"),
        ("closed_hard", variant(hard_weight=2.00,
                                ranking_weight_override=1.10),
         "validation-closed_hard"),
        ("closed_all", variant(learning_rate_override=0.00008,
                               freeze_override="all", anchor_weight=0.010),
         "validation-closed_all"),
    ]
    results = {}
    champion_rows = None
    champion_agg = {}
    for idx, (name, kwargs, mode) in enumerate(variants):
        checkpoint = ROOT / f"checkpoints/v5_7/{name}.pt"
        training = train(config, rows, checkpoint, seed_offset=17 * idx,
                         output_name=f"training-{name}.json", **kwargs)
        if champion_rows is None:
            payload, eval_rows = evaluate(
                config, checkpoint, mode,
                policies=("learned_v54", "learned_v55", "learned_v57"),
                resume=True)
            champion_rows = [r for r in eval_rows
                             if r["policy"] in ("learned_v54", "learned_v55")]
        else:
            payload, own_rows = evaluate(
                config, checkpoint, mode,
                policies=("learned_v57",), resume=True)
            eval_rows = own_rows + champion_rows
        def aggregate(policy):
            selected = [r for r in eval_rows if r["policy"] == policy]
            return {key: float(np.mean([float(r.get(key) or 0) for r in selected]))
                    for key in (
                        "utility", "coverage_final", "checkpoints_inspected",
                        "distance_m", "yield_wait_min", "near_misses",
                        "collisions", "interventions",
                        "unsafe_actions_rejected", "model_fallbacks",
                        "uncertainty_fallbacks", "ood_fallbacks", "pruned_candidates",
                        "learned_decisions", "pull_aside_events",
                        "checkpoint_deferrals", "safety_stops")}
        agg = aggregate("learned_v57")
        v54agg = aggregate("learned_v54")
        v55agg = aggregate("learned_v55")
        champion_agg = {"learned_v54": v54agg, "learned_v55": v55agg}
        best_utility = max(v54agg["utility"], v55agg["utility"])
        best_wait = min(v54agg["yield_wait_min"], v55agg["yield_wait_min"])
        best_coverage = max(v54agg["coverage_final"], v55agg["coverage_final"])
        best_inspected = max(v54agg["checkpoints_inspected"], v55agg["checkpoints_inspected"])
        best_near = min(v54agg["near_misses"], v55agg["near_misses"])
        score = (
            agg["utility"] - 2.5 * agg["yield_wait_min"]
            - 0.05 * agg["distance_m"] + 300.0 * agg["coverage_final"]
            - 1000.0 * agg["collisions"]
            - 80.0 * max(0.0, agg["near_misses"] - best_near)
            - 10.0 * max(0.0, agg["checkpoint_deferrals"] - 5.0)
            - 0.25 * max(0.0, agg["distance_m"] - (v54agg["distance_m"] + 35.0))
            - 12.0 * max(0.0, agg["yield_wait_min"] - best_wait)
            - 600.0 * max(0.0, best_coverage - agg["coverage_final"])
            - 30.0 * max(0.0, best_inspected - agg["checkpoints_inspected"])
            - 3.0 * max(0.0, best_utility - agg["utility"])
            - 0.02 * agg["unsafe_actions_rejected"]
            - 1.5 * agg["model_fallbacks"])
        results[name] = {"score": score,
                         "missions": sum(1 for r in eval_rows if r["policy"] == "learned_v57"),
                         "aggregate": agg, "champion_aggregate": champion_agg,
                         "checkpoint": str(checkpoint),
                         "validation_ranking": training["metrics"]["validation"]}
        print(name, json.dumps(results[name], indent=2), flush=True)
    best = max(results, key=lambda name: results[name]["score"])
    shutil.copyfile(ROOT / f"checkpoints/v5_7/{best}.pt",
                    ROOT / "checkpoints/v5_7/best_model.pt")
    shutil.copyfile(ROOT / f"results/v5_7/training-{best}.json",
                    ROOT / "results/v5_7/training.json")
    payload = {"selected": best, "variants": results,
               "champion_aggregate": champion_agg,
               "selection_rule": "90 paired validation missions/policy vs V5.4/V5.5; predefined closed-loop variants; KPI-margin shortfall penalties vs best champion (no wait/coverage/utility slack), collision hard penalty, then utility -2.5*wait -0.05*distance +300*coverage",
               "validation_seeds": "procedural 1076000, stress 1076100, OOD 1076200; disjoint from dataset, core final, and fresh57 seeds"}
    (ROOT / "results/v5_7/validation-selection.json").write_text(
        json.dumps(payload, indent=2))
    return payload

def _aggregate_rows(rows, policy):
    selected = [r for r in rows if r["policy"] == policy]
    keys = ("utility", "coverage_final", "checkpoints_inspected",
            "distance_m", "yield_wait_min", "near_misses", "collisions",
            "interventions", "unsafe_actions_rejected", "model_fallbacks",
            "uncertainty_fallbacks", "ood_fallbacks", "pruned_candidates",
            "learned_decisions", "pull_aside_events",
            "checkpoint_deferrals", "safety_stops")
    return {"missions": len(selected), **{
        key: float(np.mean([float(r.get(key) or 0) for r in selected]))
        for key in keys}}


def _selection_score(agg, v54agg, v55agg):
    best_utility = max(v54agg["utility"], v55agg["utility"])
    best_wait = min(v54agg["yield_wait_min"], v55agg["yield_wait_min"])
    best_coverage = max(v54agg["coverage_final"], v55agg["coverage_final"])
    best_inspected = max(v54agg["checkpoints_inspected"],
                         v55agg["checkpoints_inspected"])
    best_near = min(v54agg["near_misses"], v55agg["near_misses"])
    return (
        agg["utility"] - 2.5 * agg["yield_wait_min"]
        - 0.05 * agg["distance_m"] + 300.0 * agg["coverage_final"]
        - 1000.0 * agg["collisions"]
        - 80.0 * max(0.0, agg["near_misses"] - best_near)
        - 10.0 * max(0.0, agg["checkpoint_deferrals"] - 5.0)
        - 0.25 * max(0.0, agg["distance_m"] - (v54agg["distance_m"] + 35.0))
        - 12.0 * max(0.0, agg["yield_wait_min"] - best_wait)
        - 600.0 * max(0.0, best_coverage - agg["coverage_final"])
        - 30.0 * max(0.0, best_inspected - agg["checkpoints_inspected"])
        - 3.0 * max(0.0, best_utility - agg["utility"])
        - 0.02 * agg["unsafe_actions_rejected"]
        - 1.5 * agg["model_fallbacks"])


def _read_mission_csv(path):
    rows = []
    with Path(path).open() as handle:
        for row in csv.DictReader(handle):
            out = dict(row)
            for key, value in out.items():
                if key in ("suite", "family", "policy", "scenario_id"):
                    continue
                try:
                    out[key] = float(value)
                except (TypeError, ValueError):
                    out[key] = 0.0
            out["seed"] = int(out["seed"])
            rows.append(out)
    return rows


def confirm_top_two(config):
    """Resolve the closed_last/closed_all near-tie on disjoint seeds.

    The predefined validation score separated the top two variants by
    less than one point while they traded distance against wait and
    near misses. Confirmation adds 90 paired missions/policy on seeds
    disjoint from training, selection, core final, and fresh57. Final
    selection uses the combined 180 validation missions/policy and the
    same KPI-margin score, with Pareto aggregates reported alongside.
    No final-suite result is used.
    """
    candidates = ("closed_last", "closed_all")
    confirmation_rows = {}
    champion_rows = None
    for name in candidates:
        checkpoint = ROOT / f"checkpoints/v5_7/{name}.pt"
        policies = (("learned_v54", "learned_v55", "learned_v57")
                    if champion_rows is None else ("learned_v57",))
        _, rows = evaluate(config, checkpoint, f"confirmation-{name}",
                           policies=policies, resume=True)
        confirmation_rows[name] = [r for r in rows
                                   if r["policy"] == "learned_v57"]
        if champion_rows is None:
            champion_rows = [r for r in rows
                             if r["policy"] in ("learned_v54", "learned_v55")]
    validation_champions = [
        r for r in _read_mission_csv(
            ROOT / "results/v5_7/validation-closed_base-evaluation-missions.csv")
        if r["policy"] in ("learned_v54", "learned_v55")]
    combined_champions = validation_champions + champion_rows
    v54agg = _aggregate_rows(combined_champions, "learned_v54")
    v55agg = _aggregate_rows(combined_champions, "learned_v55")
    results = {}
    for name in candidates:
        validation_rows = [
            r for r in _read_mission_csv(
                ROOT / f"results/v5_7/validation-{name}-evaluation-missions.csv")
            if r["policy"] == "learned_v57"]
        combined = validation_rows + confirmation_rows[name]
        agg = _aggregate_rows(combined, "learned_v57")
        conf_agg = _aggregate_rows(confirmation_rows[name], "learned_v57")
        results[name] = {
            "combined_score": _selection_score(agg, v54agg, v55agg),
            "combined_aggregate": agg,
            "confirmation_aggregate": conf_agg,
            "checkpoint": str(ROOT / f"checkpoints/v5_7/{name}.pt"),
        }
        print(name, json.dumps(results[name], indent=2), flush=True)
    best = max(results, key=lambda name: results[name]["combined_score"])
    shutil.copyfile(ROOT / f"checkpoints/v5_7/{best}.pt",
                    ROOT / "checkpoints/v5_7/best_model.pt")
    shutil.copyfile(ROOT / f"results/v5_7/training-{best}.json",
                    ROOT / "results/v5_7/training.json")
    payload = {
        "selected": best,
        "candidates": results,
        "champion_combined_aggregate": {
            "learned_v54": v54agg, "learned_v55": v55agg},
        "rule": ("Top two predefined variants were within one validation "
                 "score point. Selection by same KPI-margin score on "
                 "combined 180 validation missions/policy: original 90 "
                 "plus 90 confirmation missions on disjoint seeds. "
                 "Pareto aggregates reported; no final suite used."),
        "confirmation_seeds": ("procedural 1077000, stress 1077100, "
                               "OOD 1077200; disjoint from dataset, "
                               "selection, core final, and fresh57"),
    }
    (ROOT / "results/v5_7/confirmation-selection.json").write_text(
        json.dumps(payload, indent=2))
    print(f"confirmed {best}", flush=True)
    return payload


def shadow_analysis(rows, checkpoint: Path):
    """Same-state shadow comparison: V5.5 champion vs V5.7 challenger.

    Uses held-out test decision groups.  Both models score identical
    candidate sets; neither action is executed in shadow mode.
    """
    import torch
    from fleet_sim.v5.model import AutonomyValueModel
    test = [r for r in rows if r["split"] == "test"]
    if not test:
        return {}
    x = np.asarray([r["feature_vector"] for r in test], dtype=np.float32)
    champ = torch.load(ROOT / "checkpoints/v5_5/best_model.pt",
                       map_location="cpu", weights_only=False)
    chall = torch.load(checkpoint, map_location="cpu", weights_only=False)
    def predict(payload, features, states=None):
        z = np.clip(((features - payload["feature_mean"]) / payload["feature_std"]).astype(np.float32), -6, 6)
        preds = []
        for state in (states or [payload["model_state"]]):
            model = AutonomyValueModel(payload["input_dim"], *payload["hidden"])
            model.load_state_dict(state); model.eval()
            with torch.no_grad():
                preds.append(model(torch.tensor(z)).numpy())
        return np.mean(preds, axis=0), np.std(preds, axis=0)
    champ_pred, _ = predict(champ, x, states=champ.get("ensemble_states"))
    chall_pred, disagreement = predict(
        chall, x, states=chall.get("ensemble_states"))
    groups = {}
    for i, row in enumerate(test):
        groups.setdefault(row["decision_id"], []).append(i)
    agree = 0
    champ_actions, chall_actions = Counter(), Counter()
    champ_exposure, chall_exposure = [], []
    for indices in groups.values():
        ci = indices[int(np.argmax(champ_pred[indices]))]
        hi = indices[int(np.argmax(chall_pred[indices]))]
        agree += int(test[ci]["candidate_action_id"] == test[hi]["candidate_action_id"])
        champ_actions[test[ci]["candidate_action_type"]] += 1
        chall_actions[test[hi]["candidate_action_type"]] += 1
        champ_exposure.append(float(test[ci].get("trajectory_exposure") or 0))
        chall_exposure.append(float(test[hi].get("trajectory_exposure") or 0))
    payload = {
        "decision_groups": len(groups),
        "top_action_agreement_rate": agree / max(1, len(groups)),
        "champion_action_mix": dict(champ_actions),
        "challenger_action_mix": dict(chall_actions),
        "champion_mean_chosen_exposure": float(np.mean(champ_exposure)),
        "challenger_mean_chosen_exposure": float(np.mean(chall_exposure)),
        "mean_ensemble_disagreement": float(np.mean(disagreement)),
        "split": "test",
        "note": "Identical candidate sets and states; shadow actions not executed.",
    }
    (ROOT / "results/v5_7/shadow-analysis.json").write_text(
        json.dumps(payload, indent=2))
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=[
        "generate", "train", "select", "confirm", "validate", "evaluate", "run", "pipeline", "smoke"])
    parser.add_argument("--config", default="configs/v5_7.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/v5_7/best_model.pt")
    parser.add_argument("--dataset", default="datasets/v5_7/shards")
    parser.add_argument("--family", default="warehouse")
    parser.add_argument("--seed", type=int, default=1078000)
    parser.add_argument("--ood", action="store_true")
    parser.add_argument("--stress", default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    config = load_config(ROOT / args.config)
    if args.command == "smoke":
        config["dataset_v57"]["missions_by_split"] = {
            "train": 6, "validation": 3, "test": 3, "ood": 3}
        config["dataset_v57"]["mission"]["max_decisions"] = 3
        config["training_v57"]["epochs"] = 3
    checkpoint = ROOT / args.checkpoint
    dataset = ROOT / args.dataset
    if args.command in ("generate", "pipeline", "smoke"):
        rows, manifest = generate(config, dataset, resume=not args.no_resume)
        print(json.dumps({k: manifest[k] for k in (
            "examples", "unique_environments", "unique_missions",
            "examples_per_second")}, indent=2))
        if args.command == "generate":
            return
    else:
        rows = load_dataset(dataset)
        manifest = json.loads((ROOT / "results/v5_7/dataset-manifest.json").read_text())
    if args.command in ("train", "pipeline", "smoke"):
        training = train(config, rows, checkpoint)
        print(json.dumps(training["metrics"]["validation"], indent=2))
        if args.command == "train":
            return
    elif args.command not in ("select", "confirm", "run"):
        training = json.loads((ROOT / "results/v5_7/training.json").read_text())
    if args.command in ("select", "confirm", "pipeline"):
        if args.command in ("select", "pipeline"):
            selection = select_variant(config, rows)
            print("selected", selection["selected"])
        if args.command in ("confirm", "pipeline"):
            confirmation = confirm_top_two(config)
            print("confirmed", confirmation["selected"])
        training = json.loads((ROOT / "results/v5_7/training.json").read_text())
        shadow = shadow_analysis(rows, ROOT / "checkpoints/v5_7/best_model.pt")
        print("shadow", json.dumps(shadow))
        if args.command in ("select", "confirm"):
            return
    if args.command in ("validate", "smoke"):
        payload, _ = evaluate(config, checkpoint, "validation",
                              resume=not args.no_resume)
        print("validation strongest heuristic", payload["strongest_heuristic"])
        if args.command == "validate":
            return
    if args.command in ("evaluate", "pipeline"):
        payload, _ = evaluate(config, checkpoint, "final",
                              resume=not args.no_resume)
        visuals(payload["summary"], training, manifest)
        print(json.dumps({
            "examples": manifest["examples"],
            "strongest_heuristic": payload["strongest_heuristic"],
            "checkpoint": str(checkpoint)}, indent=2))
        return
    if args.command == "run":
        layout, latent, cfg = scenario_for(
            args.family, args.seed, ood=args.ood, stress=args.stress)
        result = simulate_layout_mission(
            layout, latent, "learned_mlp", cfg,
            controller=LearnedControllerV57(str(checkpoint)))
        print(json.dumps(result.metrics, indent=2))


if __name__ == "__main__":
    main()
