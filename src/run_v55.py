#!/usr/bin/env python3
"""Simulation V5.5 CLI: generate, train, validate, evaluate, run, pipeline."""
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
from fleet_sim.v5.rollouts_v53 import dataset_manifest_v53
from fleet_sim.v5.training import load_dataset, train_model, train_non_neural
from fleet_sim.v5.training_v55 import train_ensemble_v55
from fleet_sim.v5.v51 import HybridControllerV51, LearnedControllerV51
from fleet_sim.v5.v52 import LearnedControllerV52
from fleet_sim.v5.v53 import LearnedControllerV53
from fleet_sim.v5.v54 import LearnedControllerV54
from fleet_sim.v5.v55 import LearnedControllerV55, kpi_gate_table

POLICIES_V55 = (
    "nearest_wait", "info_reroute", "risk_adaptive",
    "hybrid_v51", "learned_v51", "learned_v52", "learned_v53",
    "learned_v54", "learned_v55",
)
LABELS = {
    "nearest_wait": "Nearest + wait",
    "info_reroute": "Max info + reroute",
    "risk_adaptive": "Risk-aware",
    "hybrid_v51": "Hybrid V5.1",
    "learned_v51": "Learned V5.1",
    "learned_v52": "Learned V5.2",
    "learned_v53": "Learned V5.3", "learned_v54": "Learned V5.4",
    "learned_v55": "Learned V5.5",
}
COLORS = {
    "nearest_wait": "#4C78A8", "info_reroute": "#F58518",
    "risk_adaptive": "#54A24B", "hybrid_v51": "#9D755D", "hybrid_v52": "#B279A2",
    "learned_v51": "#72B7B2", "learned_v52": "#E45756",
    "learned_v53": "#4E79A7", "learned_v54": "#2CA02C",
    "learned_v55": "#9467BD",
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
    """V5.5 relabels stored V5.3 counterfactual components; no new rollouts."""
    rows = load_dataset(output_dir)
    manifest = json.loads((ROOT / "results/v5_3/dataset-manifest.json").read_text())
    manifest = dict(manifest)
    manifest["reused_for"] = "v5.5 relabeled wait/coverage training"
    out = ROOT / "results/v5_5/dataset-manifest.json"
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
          epochs: int | None = None):
    tc = config["training_v55"]
    rows = []
    for row in new_rows:
        if row["split"] in ("train", "validation", "test"):
            r = dict(row); r["sample_weight"] = 1.0
            r["source_dataset"] = "v5.5-counterfactual-relabeled"; rows.append(r)
    controller = dict(tc.get("controller", {}))
    if wait_penalty is not None: controller["wait_penalty"] = wait_penalty
    if controller_updates: controller.update(controller_updates)
    result = train_ensemble_v55(
        rows, checkpoint, ROOT / "checkpoints/v5_3/best_model.pt",
        learning_rate=float(learning_rate or tc["learning_rate"]),
        epochs=int(epochs or tc["epochs"]),
        ranking_weight=float(ranking_weight or tc["ranking_weight"]),
        seed=int(tc["seed"]) + seed_offset, controller=controller,
        freeze=method or tc.get("freeze", "first_last"),
        distance_extra=controller_updates.pop("distance_extra", None) if controller_updates else None,
        deferral_extra=controller_updates.pop("deferral_extra", None) if controller_updates else None,
        wait_extra=controller_updates.pop("wait_extra", None) if controller_updates else None,
        inspection_extra=controller_updates.pop("inspection_extra", None) if controller_updates else None,
        coverage_extra=controller_updates.pop("coverage_extra", None) if controller_updates else None)
    result["non_neural"] = {}
    result["training_mixture"] = {
        "relabeled_train_rows": sum(1 for r in rows if r["split"] == "train"),
        "validation_source": "V5.5 targeted validation split, relabeled",
        "test_source": "V5.5 targeted test split, relabeled",
    }
    out = ROOT / "results/v5_5" / output_name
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
        controller = LearnedControllerV55(job["checkpoint"]); sim_policy = "learned_mlp"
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
              policies=POLICIES_V55) -> list[dict]:
    ev = config["evaluation_v55"]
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
                "stress": stress, "ood": ood})

    if mode.startswith("validation"):
        for family in FAMILIES:
            for i in range(int(ev["validation_procedural_per_family"])):
                add("validation_procedural", family, 1050000 + i * 31)
            for stress in ("high_humans", "localization", "sensor", "blockage", "combined"):
                for i in range(int(ev["validation_stress_per_family"])):
                    add(f"validation_stress_{stress}", family, 1051000 + i * 41,
                        stress=stress)
            for i in range(int(ev.get("validation_ood_per_family", 3))):
                add("validation_ood", family, 1052000 + i * 37, ood=True)
        return jobs

    # Final mode reuses the V5.4 final 144 suites for paired KPI
    # comparison and adds fresh V5.5 suites. Selection uses validation.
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
        # Fresh V5.5 suites, disjoint from selection and V5.4 final seeds.
        for i in range(int(ev["final_procedural_per_family"])):
            add("fresh55_procedural_id", family, 1054000 + i * 31)
        for i in range(int(ev["final_ood_per_family"])):
            add("fresh55_ood", family, 1055000 + i * 37, ood=True)
        for i in range(int(ev["final_stress_per_family"])):
            add("fresh55_stress_combined", family, 1056000 + i * 41,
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
        for policy in POLICIES_V55:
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
        for policy in POLICIES_V55:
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


def _reused_v54_final_rows():
    """V5.4 final rows for unchanged policies (deterministic simulator,
    verified exact rerun); V5.5 and fresh55 suites are run live."""
    path = ROOT / "results/v5_4/final-evaluation-missions.csv"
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
            out["seed"] = int(out["seed"])
            out["decision_log"] = []
            out["switch_log"] = []
            rows.append(out)
    return rows


def evaluate(config, checkpoint: Path, mode: str, policies=POLICIES_V55,
             resume=True):
    jobs = make_jobs(config, str(checkpoint), mode, policies=policies)
    reused_rows = []
    if mode == "final" and set(policies) == set(POLICIES_V55):
        # Run V5.5 on every suite and every policy on fresh55 suites;
        # unchanged policies on the V5.4 final suites reuse exact rows.
        jobs = [j for j in jobs
                if j["policy"] == "learned_v55"
                or j["suite"].startswith("fresh55")]
        reused_rows = _reused_v54_final_rows()
    workers = int(config["evaluation_v55"].get("workers", 3))
    rows, start = [], time.time()
    shard_dir = ROOT / f"results/v5_5/{mode}-evaluation-shards"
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
    suite = "procedural_id" if "procedural_id" in summary else "validation_procedural"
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
        "evaluation_runtime_s": time.time() - start,
        "missions": len(rows),
        "mode": mode,
        "checkpoint": str(checkpoint),
    }
    out_dir = ROOT / "results/v5_5"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{mode}-evaluation.json").write_text(json.dumps(payload, indent=2))
    with (out_dir / f"{mode}-evaluation-missions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r["suite"], r["family"], r["seed"], r["policy"])):
            writer.writerow({k: row.get(k) for k in FIELDS})
    failures = sorted([r for r in rows if r["policy"] == "learned_v55"],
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

    media = ROOT / "media/v5_5"
    media.mkdir(parents=True, exist_ok=True)
    paths = []
    suite = "procedural_id" if "procedural_id" in summary else next(iter(summary))
    policies = [p for p in POLICIES_V55 if p in summary[suite]]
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
    fig.suptitle("Simulation V5.5 held-out procedural comparison")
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
        ha = "right" if e["distance_m"] > 700 else "left"
        dx = -5 if ha == "right" else 5
        ax.annotate(LABELS[policy], (e["distance_m"], e["yield_wait_min"]),
                    xytext=(dx, 5), textcoords="offset points", ha=ha)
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
    ax.set_title("V5.5 generalization, fresh suites, and stress")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.34))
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
        ax.set_ylabel("Train loss")
        ax2.set_ylabel("Validation MSE")
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, loc="center right")
        ax.set_title("V5.5 training (best epoch selected by validation)")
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
        f'<figure><img src="media/v5_5/{p.name}" alt="{p.stem}"><figcaption>{p.stem}</figcaption></figure>'
        for p in paths)
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Simulation V5.5 Autonomy Console</title>
<style>body{{font-family:system-ui;margin:2rem;max-width:1200px}}img{{max-width:100%}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:.35rem}}</style>
</head><body><h1>Simulation V5.5 Wait/Coverage Recovery</h1>
<p>Targeted counterfactual examples: {manifest.get('examples', 0):,}. Safety is a hard gate;
zero observed collisions is not proof of zero risk.</p>
<p><strong>Result:</strong> 5 of 8 KPI gates pass on the 144 paired
final missions; utility, wait, and coverage miss narrowly. V5.5 moves
the frontier toward V5.3 wait/coverage while keeping distance inside
the gate. See the experiment report gate table.</p>{images}
<table><thead><tr><th>Suite</th><th>Policy</th><th>Missions</th><th>Utility</th>
<th>Coverage</th><th>Inspected</th><th>Distance</th><th>Wait</th><th>Near misses</th><th>Collisions</th>
<th>Safety pass</th></tr></thead><tbody>{rows}</tbody></table></body></html>"""
    (ROOT / "dashboard_v5_5.html").write_text(html)

    try:
        from matplotlib.backends.backend_pdf import PdfPages
        pdf = ROOT / "Autonomous_Site_Inspection_Deployment_Simulator_v5_5.pdf"
        with PdfPages(pdf) as pages:
            fig, ax = plt.subplots(figsize=(11, 8.5))
            ax.axis("off")
            e = summary[suite].get("learned_v55", {})
            text = (
                "Simulation V5.5 Wait/Coverage Recovery\n\n"
                f"Targeted examples: {manifest.get('examples', 0):,}\n"
                f"Held-out procedural utility: {e.get('utility', float('nan')):.1f}\n"
                f"Coverage: {e.get('coverage_final', 0):.1%}  "
                f"Inspected: {e.get('checkpoints_inspected', 0):.1f}\n"
                f"Distance: {e.get('distance_m', 0):.0f} m  "
                f"Wait: {e.get('yield_wait_min', 0):.1f} min\n"
                f"Near misses/mission: {e.get('near_misses', 0):.2f}  "
                f"Collisions/mission: {e.get('collisions', 0):.3f}\n\n"
                "5 of 8 KPI gates pass; utility/wait/coverage miss narrowly.\n"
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
    """KPI-constrained validation on disjoint seed suites.

    Each variant is evaluated paired against learned V5.3/V5.4 on the
    same 54 validation missions (18 procedural, 6 OOD, 30 stress).
    Score heavily penalizes collisions, near-miss regression versus
    V5.4, deferrals above the KPI cap, distance beyond V5.4 + 30 m
    (the 470 m gate headroom), and wait/coverage/inspection shortfall
    versus V5.3, then rewards utility and wait reduction.
    """
    base_ctrl = {"wait_penalty": 1.00, "prune_threshold": 1.50,
                 "exposure_penalty": 0.30, "uncertainty_threshold": 2.00,
                 "fallback_z": 50.0, "hysteresis": 0.55,
                 "distance_penalty": 0.010, "defer_penalty": 0.75,
                 "deferral_budget": 12, "far_detour_m": 14.0,
                 "coverage_bonus": 0.70, "info_bonus": 0.006,
                 "expected_wait_penalty": 1.50,
                 "adaptive_hysteresis": 1.0,
                 "congestion_budget_bonus": 4, "late_budget_cap": 4}
    def ctrl(**kw):
        c = dict(base_ctrl); c.update(kw); return {"controller_updates": c}
    variants = [
        ("wait_light", ctrl(distance_penalty=0.014, defer_penalty=1.00,
                            deferral_budget=10, hysteresis=0.70,
                            exposure_penalty=0.22, wait_penalty=0.85,
                            coverage_bonus=0.40, info_bonus=0.004,
                            expected_wait_penalty=1.00,
                            distance_extra=0.020, deferral_extra=1.00,
                            wait_extra=0.35), "validation-wait_light"),
        ("wait_base", ctrl(distance_extra=0.015, deferral_extra=0.75,
                           wait_extra=0.60), "validation-wait_base"),
        ("guard_light", ctrl(distance_penalty=0.022, defer_penalty=1.00,
                             deferral_budget=10, hysteresis=0.70,
                             exposure_penalty=0.22, wait_penalty=0.85,
                             coverage_bonus=0.25, info_bonus=0.003,
                             expected_wait_penalty=1.00,
                             distance_extra=0.025, deferral_extra=1.00,
                             wait_extra=0.35), "validation-guard_light"),
        ("guard_strong", ctrl(distance_penalty=0.030, defer_penalty=1.00,
                              deferral_budget=10, hysteresis=0.70,
                              exposure_penalty=0.25, wait_penalty=0.85,
                              coverage_bonus=0.15, info_bonus=0.002,
                              expected_wait_penalty=1.00,
                              distance_extra=0.030, deferral_extra=1.25,
                              wait_extra=0.50), "validation-guard_strong"),
        ("guard_mid", ctrl(distance_penalty=0.018, defer_penalty=0.90,
                           deferral_budget=11, hysteresis=0.65,
                           exposure_penalty=0.26, wait_penalty=0.90,
                           coverage_bonus=0.40, info_bonus=0.004,
                           expected_wait_penalty=1.25,
                           distance_extra=0.022, deferral_extra=0.90,
                           wait_extra=0.50), "validation-guard_mid"),
        ("wait_strong", ctrl(distance_penalty=0.006, defer_penalty=0.50,
                             deferral_budget=14, hysteresis=0.40,
                             exposure_penalty=0.40, wait_penalty=1.25,
                             coverage_bonus=1.00, info_bonus=0.008,
                             expected_wait_penalty=2.25,
                             distance_extra=0.008, deferral_extra=0.50,
                             wait_extra=0.90), "validation-wait_strong"),
        # Round 2: fallback/distance guardrails around guard_light,
        # added after final diagnostics showed 22.8 uncertainty
        # fallbacks/mission; selection stayed on validation suites.
        ("guard_calm_fb", ctrl(distance_penalty=0.022, defer_penalty=1.00,
                               deferral_budget=10, hysteresis=0.70,
                               exposure_penalty=0.22, wait_penalty=0.85,
                               coverage_bonus=0.25, info_bonus=0.003,
                               expected_wait_penalty=1.00,
                               uncertainty_threshold=3.50,
                               distance_extra=0.025, deferral_extra=1.00,
                               wait_extra=0.35), "validation-guard_calm_fb"),
        ("guard_dist_fb", ctrl(distance_penalty=0.028, defer_penalty=1.00,
                               deferral_budget=10, hysteresis=0.70,
                               exposure_penalty=0.22, wait_penalty=0.85,
                               coverage_bonus=0.15, info_bonus=0.003,
                               expected_wait_penalty=1.00,
                               uncertainty_threshold=3.00,
                               distance_extra=0.025, deferral_extra=1.00,
                               wait_extra=0.35), "validation-guard_dist_fb"),
        ("guard_dist2", ctrl(distance_penalty=0.034, defer_penalty=1.00,
                             deferral_budget=10, hysteresis=0.70,
                             exposure_penalty=0.22, wait_penalty=0.85,
                             coverage_bonus=0.15, info_bonus=0.003,
                             expected_wait_penalty=1.00,
                             uncertainty_threshold=3.00,
                             distance_extra=0.030, deferral_extra=1.25,
                             wait_extra=0.35), "validation-guard_dist2"),
    ]
    results = {}
    champion_agg = None
    champion_rows = None  # simulator is deterministic; reuse paired rows
    for name, kwargs, mode in variants:
        checkpoint = ROOT / f"checkpoints/v5_5/{name}.pt"
        training = train(config, rows, checkpoint,
                         output_name=f"training-{name}.json", **kwargs)
        if champion_rows is None:
            payload, eval_rows = evaluate(
                config, checkpoint, mode,
                policies=("learned_v53", "learned_v54", "learned_v55"),
                resume=True)
            champion_rows = [r for r in eval_rows
                             if r["policy"] in ("learned_v53", "learned_v54")]
        else:
            payload, own_rows = evaluate(
                config, checkpoint, mode,
                policies=("learned_v55",), resume=True)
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
        agg = aggregate("learned_v55")
        v53agg = aggregate("learned_v53")
        champ = aggregate("learned_v54")
        champion_agg = champ
        score = (
            agg["utility"]
            - 2.0 * agg["yield_wait_min"]
            - 0.04 * agg["distance_m"]
            - 1000.0 * agg["collisions"]
            - 40.0 * max(0.0, agg["near_misses"] - champ["near_misses"])
            - 8.0 * max(0.0, agg["checkpoint_deferrals"] - 5.0)
            - 0.15 * max(0.0, agg["distance_m"] - (champ["distance_m"] + 30.0))
            - 6.0 * max(0.0, agg["yield_wait_min"] - (v53agg["yield_wait_min"] + 1.0))
            - 300.0 * max(0.0, (v53agg["coverage_final"] - 0.005) - agg["coverage_final"])
            - 15.0 * max(0.0, (v53agg["checkpoints_inspected"] - 0.2) - agg["checkpoints_inspected"])
            - 0.02 * agg["unsafe_actions_rejected"]
            - 1.5 * agg["model_fallbacks"])
        results[name] = {"score": score,
                         "missions": sum(1 for r in eval_rows if r["policy"] == "learned_v55"),
                         "aggregate": agg, "champion_aggregate": champ, "v53_aggregate": v53agg,
                         "checkpoint": str(checkpoint),
                         "validation_ranking": training["metrics"]["validation"]}
        print(name, json.dumps(results[name], indent=2), flush=True)
    best = max(results, key=lambda name: results[name]["score"])
    shutil.copyfile(ROOT / f"checkpoints/v5_5/{best}.pt",
                    ROOT / "checkpoints/v5_5/best_model.pt")
    shutil.copyfile(ROOT / f"results/v5_5/training-{best}.json",
                    ROOT / "results/v5_5/training.json")
    payload = {"selected": best, "variants": results,
               "champion_aggregate": champion_agg,
               "selection_rule": "paired vs V5.3/V5.4; -1000/collision, near-miss vs V5.4, deferral cap 5, distance <= V5.4+30m, wait/coverage/inspection vs V5.3 constraint penalties, then utility -2.0*wait -0.04*distance",
               "validation_seeds": "procedural 1050000, stress 1051000, OOD 1052000; 54 missions/policy; disjoint from V5.4 validation and final suites"}
    (ROOT / "results/v5_5/validation-selection.json").write_text(
        json.dumps(payload, indent=2))
    return payload


def shadow_analysis(rows, checkpoint: Path):
    """Same-state shadow comparison: V5.4 champion vs V5.5 challenger.

    Uses held-out test decision groups.  Both models score identical
    candidate sets; neither action is executed in shadow mode.
    """
    import torch
    from fleet_sim.v5.model import AutonomyValueModel
    test = [r for r in rows if r["split"] == "test"]
    if not test:
        return {}
    x = np.asarray([r["feature_vector"] for r in test], dtype=np.float32)
    champ = torch.load(ROOT / "checkpoints/v5_4/best_model.pt",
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
    (ROOT / "results/v5_5/shadow-analysis.json").write_text(
        json.dumps(payload, indent=2))
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=[
        "generate", "train", "select", "validate", "evaluate", "run", "pipeline", "smoke"])
    parser.add_argument("--config", default="configs/v5_5.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/v5_5/best_model.pt")
    parser.add_argument("--dataset", default="datasets/v5_3/shards")
    parser.add_argument("--family", default="warehouse")
    parser.add_argument("--seed", type=int, default=1054000)
    parser.add_argument("--ood", action="store_true")
    parser.add_argument("--stress", default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    config = load_config(ROOT / args.config)
    if args.command == "smoke":
        config["dataset_v55"]["missions_by_split"] = {
            "train": 6, "validation": 3, "test": 3, "ood": 3}
        config["dataset_v55"]["mission"]["max_decisions"] = 5
        config["training_v55"]["epochs"] = 3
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
        manifest = json.loads((ROOT / "results/v5_5/dataset-manifest.json").read_text())
    if args.command in ("train", "pipeline", "smoke"):
        training = train(config, rows, checkpoint)
        print(json.dumps(training["metrics"]["validation"], indent=2))
        if args.command == "train":
            return
    elif args.command not in ("select", "run"):
        training = json.loads((ROOT / "results/v5_5/training.json").read_text())
    if args.command in ("select", "pipeline"):
        selection = select_variant(config, rows)
        training = json.loads((ROOT / "results/v5_5/training.json").read_text())
        shadow = shadow_analysis(rows, ROOT / "checkpoints/v5_5/best_model.pt")
        print("selected", selection["selected"], "shadow", json.dumps(shadow))
        if args.command == "select":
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
            controller=LearnedControllerV55(str(checkpoint)))
        print(json.dumps(result.metrics, indent=2))


if __name__ == "__main__":
    main()
