#!/usr/bin/env python3
"""Simulation V5.1 CLI: generate, train, validate, evaluate, run, pipeline."""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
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
from fleet_sim.v5.rollouts_v51 import (dataset_manifest_v51,
                                       generate_mission_examples_v51,
                                       make_jobs_v51)
from fleet_sim.v5.training import load_dataset, train_model, train_non_neural
from fleet_sim.v5.v51 import HybridControllerV51, LearnedControllerV51

POLICIES_V51 = (
    "nearest_wait", "info_reroute", "risk_adaptive", "hybrid",
    "hybrid_v51", "learned_mlp", "learned_v51",
)
LABELS = {
    "nearest_wait": "Nearest + wait",
    "info_reroute": "Max info + reroute",
    "risk_adaptive": "Risk-aware",
    "hybrid": "Hybrid V5",
    "hybrid_v51": "Hybrid V5.1",
    "learned_mlp": "Learned V5",
    "learned_v51": "Learned V5.1",
}
COLORS = {
    "nearest_wait": "#4C78A8", "info_reroute": "#F58518",
    "risk_adaptive": "#54A24B", "hybrid": "#B279A2",
    "hybrid_v51": "#9D755D", "learned_mlp": "#E45756",
    "learned_v51": "#72B7B2",
}
FIELDS = [
    "suite", "family", "seed", "policy", "scenario_id", "utility",
    "coverage_final", "checkpoints_total", "checkpoints_inspected",
    "distance_m", "yield_wait_min", "near_misses", "collisions",
    "human_collisions", "static_collisions", "interventions",
    "safety_gate_pass", "safety_overrides", "unsafe_actions_proposed",
    "unsafe_actions_rejected", "model_fallbacks", "learned_decisions",
    "strategy_switches", "pull_aside_events", "checkpoint_deferrals",
    "safety_stops", "decision_outcomes_wait", "decision_outcomes_reroute",
    "decision_outcomes_defer", "elapsed_minutes",
    "time_to_first_inspection_min", "inference_latency_ms_mean",
    "inference_latency_ms_p95", "runtime_s",
]


def load_config(path):
    return yaml.safe_load(Path(path).read_text())


def generate(config, output_dir: Path, resume=True):
    jobs = make_jobs_v51(config)
    workers = int(config["dataset_v51"].get("workers", 3))
    shard_size = int(config["dataset_v51"].get("shard_missions", 10))
    shards = [jobs[i:i + shard_size] for i in range(0, len(jobs), shard_size)]
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows, mission_meta, start = [], [], time.time()
    for shard_index, shard_jobs in enumerate(shards):
        shard_path = output_dir / f"shard-{shard_index:04d}.parquet"
        meta_path = output_dir / f"shard-{shard_index:04d}.json"
        if resume and shard_path.exists() and meta_path.exists():
            rows = load_dataset(shard_path)
            meta = json.loads(meta_path.read_text())
            print(f"resume v5.1 shard {shard_index}: {len(rows)} examples", flush=True)
        else:
            rows, meta = [], []
            with ProcessPoolExecutor(max_workers=workers,
                                     mp_context=mp.get_context("spawn")) as pool:
                futures = [pool.submit(generate_mission_examples_v51, job)
                           for job in shard_jobs]
                for future in as_completed(futures):
                    result = future.result()
                    rows.extend(result["rows"])
                    meta.append({k: v for k, v in result.items() if k != "rows"})
            write_shard(rows, shard_path)
            meta_path.write_text(json.dumps(meta, indent=2))
            print(f"v5.1 shard {shard_index}/{len(shards)-1}: {len(rows)} examples, "
                  f"{len(all_rows)+len(rows)} total, {time.time()-start:.1f}s", flush=True)
        all_rows.extend(rows)
        mission_meta.extend(meta)
    manifest = dataset_manifest_v51(all_rows, jobs, time.time() - start, config)
    manifest["missions_meta"] = mission_meta
    out = ROOT / "results/v5_1/dataset-manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2))
    return all_rows, manifest


def relabel_old_row(row: dict, weight: float) -> dict:
    """Approximate V5.1 reward for V5 rows from stored raw deltas.

    V5 rows did not store deferral/safety-stop deltas, so those two terms
    cannot be reconstructed exactly.  All other V5.1 weight changes are
    applied from stored components; the limitation is documented.
    """
    r = dict(row)
    horizon_min = float(r.get("rollout_horizon_s", 180)) / 60.0
    adjustment = (
        2.0 * float(r.get("priority_weighted_inspection_delta", 0))
        - 0.010 * float(r.get("coverage_delta_m2", 0))
        + 0.006 * float(r.get("distance_traveled_m", 0))
        - 0.90 * float(r.get("waiting_time_min", 0))
        - 1.0 * float(r.get("operator_interventions", 0))
        - 1.5 * float(r.get("near_misses", 0))
        - 50.0 * float(r.get("collision_occurred", 0))
        - 0.17 * horizon_min
    )
    r["rollout_return"] = float(r["rollout_return"]) + adjustment
    r["sample_weight"] = weight
    r["source_dataset"] = "v5-relabelled"
    return r


def train(config, new_rows, checkpoint: Path, seed_offset: int = 0,
          wait_penalty: float | None = None):
    tc = config["training_v51"]
    old_rows = load_dataset(ROOT / "datasets/v5/shards")
    rows = []
    if float(tc["old_train_weight"]) > 0:
        for row in old_rows:
            if row["split"] == "train":
                rows.append(relabel_old_row(row, float(tc["old_train_weight"])))
    for row in new_rows:
        r = dict(row)
        if r["split"] == "train":
            r["sample_weight"] = float(tc["new_train_weight"])
            r["source_dataset"] = "v5.1-targeted"
            rows.append(r)
        elif r["split"] in ("validation", "test"):
            r["sample_weight"] = 1.0
            rows.append(r)
    controller = dict(tc.get("controller", {}))
    if wait_penalty is not None:
        controller["wait_penalty"] = wait_penalty
    result = train_model(
        rows, checkpoint, epochs=int(tc["epochs"]),
        batch_size=int(tc["batch_size"]),
        learning_rate=float(tc["learning_rate"]),
        weight_decay=float(tc["weight_decay"]),
        ranking_weight=float(tc["ranking_weight"]),
        seed=int(tc["seed"]) + seed_offset,
        hidden=tuple(tc["hidden"]),
        label_clip=tuple(tc["label_clip"]),
        clip_z=float(tc["clip_z"]), selection=str(tc["selection"]),
        payload_extra={"version": "v5.1", "controller": controller,
                       "reward_weights": "v5.1-wait-calibrated"})
    result["non_neural"] = train_non_neural(rows)
    result["training_mixture"] = {
        "old_v5_train_rows": sum(1 for r in rows if r.get("source_dataset") == "v5-relabelled"),
        "new_v51_train_rows": sum(1 for r in rows if r.get("source_dataset") == "v5.1-targeted"),
        "old_train_weight": tc["old_train_weight"],
        "new_train_weight": tc["new_train_weight"],
        "validation_source": "V5.1 targeted validation split only",
        "test_source": "V5.1 targeted test split only",
    }
    out = ROOT / "results/v5_1/training.json"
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
    if policy == "hybrid":
        controller = HybridController()
    elif policy == "hybrid_v51":
        controller = HybridControllerV51()
        sim_policy = "hybrid"
    elif policy == "learned_mlp":
        controller = LearnedController(job["v5_checkpoint"])
    elif policy == "learned_v51":
        controller = LearnedControllerV51(job["checkpoint"])
        sim_policy = "learned_mlp"
    start = time.time()
    result = simulate_layout_mission(layout, latent, sim_policy, config,
                                     controller=controller)
    metrics = dict(result.metrics)
    metrics.setdefault("model_fallbacks", 0)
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
              policies=POLICIES_V51) -> list[dict]:
    ev = config["evaluation_v51"]
    jobs = []

    def add(suite, family, seed, stress=None, ood=False):
        for policy in policies:
            jobs.append({
                "suite": suite, "family": family, "seed": seed,
                "policy": policy, "checkpoint": checkpoint,
                "v5_checkpoint": str(ROOT / "checkpoints/v5/best_model.pt"),
                "stress": stress, "ood": ood})

    if mode.startswith("validation"):
        for family in FAMILIES:
            for i in range(int(ev["validation_procedural_per_family"])):
                add("validation_procedural", family, 800000 + i * 31)
            for stress in ("high_humans", "localization", "sensor", "blockage", "combined"):
                for i in range(int(ev["validation_stress_per_family"])):
                    add(f"validation_stress_{stress}", family, 810000 + i * 41,
                        stress=stress)
            for i in range(3):
                add("validation_ood", family, 820000 + i * 37, ood=True)
        return jobs

    # Final mode reuses the exact V5 suites for paired V5 comparison and
    # adds fresh V5.1 suites.  V5 suite reuse is documented; model and
    # controller selection use validation seeds above, not these suites.
    for family in FAMILIES:
        for i in range(int(ev["final_original_replications"])):
            add("original_v4", family, 900 + i)
            add("fresh_original_v4", family, 970 + i)
        for i in range(int(ev["final_procedural_per_family"])):
            add("procedural_id", family, 500000 + i * 31)
            add("fresh_procedural_id", family, 870000 + i * 31)
        for i in range(int(ev["final_ood_per_family"])):
            add("ood", family, 600000 + i * 37, ood=True)
            add("fresh_ood", family, 880000 + i * 37, ood=True)
        for stress in ("high_humans", "localization", "sensor", "blockage", "combined"):
            for i in range(int(ev["final_stress_per_family"])):
                add(f"stress_{stress}", family, 700000 + i * 41, stress=stress)
                add(f"fresh_stress_{stress}", family, 890000 + i * 41, stress=stress)
    return jobs


def summarize(rows: list[dict]) -> dict:
    rng = np.random.default_rng(20270101)
    summary = {}
    keys = ["utility", "coverage_final", "checkpoints_inspected", "distance_m",
            "yield_wait_min", "near_misses", "collisions", "interventions",
            "safety_gate_pass", "safety_overrides", "unsafe_actions_proposed",
            "model_fallbacks", "elapsed_minutes",
            "time_to_first_inspection_min", "inference_latency_ms_mean",
            "inference_latency_ms_p95", "pull_aside_events",
            "checkpoint_deferrals", "safety_stops"]
    for suite in sorted({r["suite"] for r in rows}):
        summary[suite] = {}
        for policy in POLICIES_V51:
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
    rng = np.random.default_rng(20270102)
    out = {}
    for suite in sorted({r["suite"] for r in rows}):
        base = {(r["family"], r["seed"]): r for r in rows
                if r["suite"] == suite and r["policy"] == baseline}
        out[suite] = {}
        for policy in POLICIES_V51:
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


def evaluate(config, checkpoint: Path, mode: str, policies=POLICIES_V51,
             resume=True):
    jobs = make_jobs(config, str(checkpoint), mode, policies=policies)
    workers = int(config["evaluation_v51"].get("workers", 3))
    rows, start = [], time.time()
    shard_dir = ROOT / f"results/v5_1/{mode}-evaluation-shards"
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
    summary = summarize(rows)
    suite = "procedural_id" if "procedural_id" in summary else "validation_procedural"
    heuristic = [p for p in summary[suite] if not p.startswith("learned")]
    strongest = (max(heuristic, key=lambda p: summary[suite][p]["utility"])
                 if heuristic else "learned_v51")
    payload = {
        "summary": summary,
        "strongest_heuristic": strongest,
        "paired_vs_strongest": paired_deltas(rows, strongest),
        "paired_vs_learned_v5": paired_deltas(rows, "learned_mlp"),
        "paired_vs_hybrid_v5": paired_deltas(rows, "hybrid"),
        "evaluation_runtime_s": time.time() - start,
        "missions": len(rows),
        "mode": mode,
        "checkpoint": str(checkpoint),
    }
    out_dir = ROOT / "results/v5_1"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{mode}-evaluation.json").write_text(json.dumps(payload, indent=2))
    with (out_dir / f"{mode}-evaluation-missions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r["suite"], r["family"], r["seed"], r["policy"])):
            writer.writerow({k: row.get(k) for k in FIELDS})
    failures = sorted([r for r in rows if r["policy"] == "learned_v51"],
                      key=lambda r: r["utility"])[:20]
    (out_dir / f"{mode}-failure-analysis.json").write_text(json.dumps([
        {k: r.get(k) for k in FIELDS + ["decision_log"]} for r in failures], indent=2))
    return payload, rows


def visuals(summary, training, manifest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    media = ROOT / "media/v5_1"
    media.mkdir(parents=True, exist_ok=True)
    paths = []
    suite = "procedural_id" if "procedural_id" in summary else next(iter(summary))
    policies = [p for p in POLICIES_V51 if p in summary[suite]]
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
    fig.suptitle("Simulation V5.1 held-out procedural comparison")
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
        ax.annotate(LABELS[policy], (e["distance_m"], e["yield_wait_min"]),
                    xytext=(5, 5), textcoords="offset points")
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
    ax.set_title("V5.1 generalization, fresh suites, and stress")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    p = media / "generalization.png"
    fig.savefig(p, dpi=170)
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
        ax.set_title("V5.1 training")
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
                     f"<td>{e['yield_wait_min']:.1f}</td><td>{e['collisions']:.3f}</td>"
                     f"<td>{e['safety_gate_pass']:.1%}</td></tr>")
    images = "".join(
        f'<figure><img src="media/v5_1/{p.name}" alt="{p.stem}"><figcaption>{p.stem}</figcaption></figure>'
        for p in paths)
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Simulation V5.1 Autonomy Console</title>
<style>body{{font-family:system-ui;margin:2rem;max-width:1200px}}img{{max-width:100%}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:.35rem}}</style>
</head><body><h1>Simulation V5.1 Learned Adaptive Autonomy</h1>
<p>Targeted counterfactual examples: {manifest.get('examples', 0):,}. Safety is a hard gate;
zero observed collisions is not proof of zero risk.</p>{images}
<table><thead><tr><th>Suite</th><th>Policy</th><th>Missions</th><th>Utility</th>
<th>Coverage</th><th>Inspected</th><th>Distance</th><th>Wait</th><th>Collisions</th>
<th>Safety pass</th></tr></thead><tbody>{rows}</tbody></table></body></html>"""
    (ROOT / "dashboard_v5_1.html").write_text(html)

    try:
        from matplotlib.backends.backend_pdf import PdfPages
        pdf = ROOT / "Autonomous_Site_Inspection_Deployment_Simulator_v5_1.pdf"
        with PdfPages(pdf) as pages:
            fig, ax = plt.subplots(figsize=(11, 8.5))
            ax.axis("off")
            e = summary[suite].get("learned_v51", {})
            text = (
                "Simulation V5.1 Learned Adaptive Autonomy\n\n"
                f"Targeted examples: {manifest.get('examples', 0):,}\n"
                f"Held-out procedural utility: {e.get('utility', float('nan')):.1f}\n"
                f"Coverage: {e.get('coverage_final', 0):.1%}  "
                f"Inspected: {e.get('checkpoints_inspected', 0):.1f}\n"
                f"Distance: {e.get('distance_m', 0):.0f} m  "
                f"Wait: {e.get('yield_wait_min', 0):.1f} min\n"
                f"Collisions/mission: {e.get('collisions', 0):.3f}\n\n"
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=[
        "generate", "train", "validate", "evaluate", "run", "pipeline", "smoke"])
    parser.add_argument("--config", default="configs/v5_1.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/v5_1/best_model.pt")
    parser.add_argument("--dataset", default="datasets/v5_1/shards")
    parser.add_argument("--family", default="warehouse")
    parser.add_argument("--seed", type=int, default=870000)
    parser.add_argument("--ood", action="store_true")
    parser.add_argument("--stress", default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    config = load_config(ROOT / args.config)
    if args.command == "smoke":
        config["dataset_v51"]["missions_by_split"] = {
            "train": 6, "validation": 3, "test": 3, "ood": 3}
        config["dataset_v51"]["mission"]["max_decisions"] = 5
        config["training_v51"]["epochs"] = 3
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
        manifest = json.loads((ROOT / "results/v5_1/dataset-manifest.json").read_text())
    if args.command in ("train", "pipeline", "smoke"):
        training = train(config, rows, checkpoint)
        print(json.dumps(training["metrics"]["validation"], indent=2))
        if args.command == "train":
            return
    else:
        training = json.loads((ROOT / "results/v5_1/training.json").read_text())
    if args.command in ("validate", "pipeline", "smoke"):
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
            controller=LearnedControllerV51(str(checkpoint)))
        print(json.dumps(result.metrics, indent=2))


if __name__ == "__main__":
    main()
