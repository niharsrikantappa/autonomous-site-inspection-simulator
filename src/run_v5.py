#!/usr/bin/env python3
"""Simulation V5 CLI: generate, train, evaluate, run, ablate, pipeline."""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml

from fleet_sim.v5.evaluation import (_run_one, make_evaluation_jobs,
                                     paired_deltas, summarize)
from fleet_sim.v5.rollouts import (dataset_manifest, generate_mission_examples,
                                   make_jobs, write_shard)
from fleet_sim.v5.training import load_dataset, train_model, train_non_neural
from fleet_sim.v5.visualization import make_dashboard, make_pdf, make_visuals


def load_config(path):
    return yaml.safe_load(Path(path).read_text())


def generate(config, output_dir: Path, resume=True):
    jobs = make_jobs(config); workers = int(config["dataset"].get("workers",3))
    shard_size = int(config["dataset"].get("shard_missions",20))
    shards = [jobs[i:i+shard_size] for i in range(0,len(jobs),shard_size)]
    output_dir.mkdir(parents=True,exist_ok=True)
    all_rows=[]; mission_meta=[]; start=time.time()
    for shard_index, shard_jobs in enumerate(shards):
        shard_path = output_dir / f"shard-{shard_index:04d}.parquet"
        meta_path = output_dir / f"shard-{shard_index:04d}.json"
        if resume and shard_path.exists() and meta_path.exists():
            rows = load_dataset(shard_path); meta=json.loads(meta_path.read_text())
            print(f"resume shard {shard_index}: {len(rows)} examples",flush=True)
        else:
            rows=[]; meta=[]
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
                futures=[pool.submit(generate_mission_examples,job) for job in shard_jobs]
                for future in as_completed(futures):
                    result=future.result(); rows.extend(result["rows"])
                    meta.append({k:v for k,v in result.items() if k!="rows"})
            write_shard(rows,shard_path); meta_path.write_text(json.dumps(meta,indent=2))
            print(f"shard {shard_index}/{len(shards)-1}: {len(rows)} examples, "
                  f"{len(all_rows)+len(rows)} total, {time.time()-start:.1f}s",flush=True)
        all_rows.extend(rows); mission_meta.extend(meta)
    manifest=dataset_manifest(all_rows,jobs,time.time()-start,config)
    manifest["missions_meta"]=mission_meta
    (ROOT/"results/v5/dataset-manifest.json").parent.mkdir(parents=True,exist_ok=True)
    (ROOT/"results/v5/dataset-manifest.json").write_text(json.dumps(manifest,indent=2))
    return all_rows,manifest


def train(config, rows, checkpoint: Path):
    tc=config["training"]
    result=train_model(rows,checkpoint,epochs=int(tc["epochs"]),
        batch_size=int(tc["batch_size"]),learning_rate=float(tc["learning_rate"]),
        weight_decay=float(tc["weight_decay"]),ranking_weight=float(tc["ranking_weight"]),
        seed=int(tc["seed"]),hidden=tuple(tc["hidden"]),
        label_clip=tuple(tc["label_clip"]) if tc.get("label_clip") else None)
    result["non_neural"]=train_non_neural(rows)
    (ROOT/"results/v5/training.json").write_text(json.dumps(result,indent=2))
    return result


def evaluate(config, checkpoint: Path):
    jobs=make_evaluation_jobs(config,str(checkpoint))
    workers=int(config["evaluation"].get("workers",3)); rows=[]; start=time.time()
    shard_dir=ROOT/"results/v5/evaluation-shards"; shard_dir.mkdir(parents=True,exist_ok=True)
    chunks=[jobs[i:i+25] for i in range(0,len(jobs),25)]
    for chunk_index,chunk in enumerate(chunks):
        shard_path=shard_dir/f"shard-{chunk_index:03d}.json"
        if shard_path.exists():
            chunk_rows=json.loads(shard_path.read_text())
            print(f"resume evaluation shard {chunk_index}: {len(chunk_rows)} missions",flush=True)
        else:
            chunk_rows=[]
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
                futures=[pool.submit(_run_one,job) for job in chunk]
                for future in as_completed(futures):
                    chunk_rows.append(future.result())
            shard_path.write_text(json.dumps(chunk_rows))
            print(f"evaluation shard {chunk_index}/{len(chunks)-1}: "
                  f"{len(rows)+len(chunk_rows)}/{len(jobs)} {time.time()-start:.1f}s",flush=True)
        rows.extend(chunk_rows)
    summary=summarize(rows)
    # Strongest heuristic is selected on procedural ID utility, excluding learned.
    suite="procedural_id" if "procedural_id" in summary else next(iter(summary))
    strongest=max((p for p in summary[suite] if p!="learned_mlp"),
                  key=lambda p:summary[suite][p]["utility"])
    payload={"summary":summary,"strongest_heuristic":strongest,
             "paired_vs_strongest":paired_deltas(rows,strongest),
             "paired_vs_risk_adaptive":paired_deltas(rows,"risk_adaptive"),
             "evaluation_runtime_s":time.time()-start,"missions":len(rows)}
    (ROOT/"results/v5/evaluation.json").write_text(json.dumps(payload,indent=2))
    fields=["suite","family","seed","policy","scenario_id","utility","coverage_final",
            "checkpoints_total","checkpoints_inspected","distance_m","yield_wait_min",
            "near_misses","collisions","interventions","safety_gate_pass",
            "safety_overrides","unsafe_actions_proposed","unsafe_actions_rejected",
            "learned_decisions","strategy_switches","elapsed_minutes",
            "time_to_first_inspection_min","inference_latency_ms_mean",
            "inference_latency_ms_p95","runtime_s"]
    with (ROOT/"results/v5/evaluation-missions.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader()
        for row in sorted(rows,key=lambda r:(r["suite"],r["family"],r["seed"],r["policy"])):
            writer.writerow({k:row.get(k) for k in fields})
    failures=sorted([r for r in rows if r["policy"]=="learned_mlp"],
                    key=lambda r:r["utility"])[:20]
    (ROOT/"results/v5/failure-analysis.json").write_text(json.dumps([
        {k:r.get(k) for k in fields+["decision_log"]} for r in failures],indent=2))
    return payload,rows


def ablations(config, rows):
    import numpy as np
    from fleet_sim.v5.observations import FEATURE_NAMES
    tc=config["training"]; out={}
    def run(name,mask=None,max_rows=None,hidden=None,ranking=None):
        result=train_model(rows,ROOT/f"checkpoints/v5/ablation-{name}.pt",
            epochs=min(25,int(tc["epochs"])),batch_size=int(tc["batch_size"]),
            learning_rate=float(tc["learning_rate"]),weight_decay=float(tc["weight_decay"]),
            ranking_weight=float(tc["ranking_weight"] if ranking is None else ranking),
            seed=int(tc["seed"]),hidden=tuple(hidden or tc["hidden"]),
            feature_mask=mask,max_train_rows=max_rows)
        out[name]={"parameters":result["parameters"],"train_rows":result["train_rows"],
                   "test":result["metrics"]["test"]}
        print("ablation",name,out[name]["test"]["pairwise_ranking_accuracy"],flush=True)
    train_count=sum(1 for r in rows if r["split"]=="train")
    run("data-25pct",max_rows=max(1000,train_count//4))
    run("data-50pct",max_rows=max(1000,train_count//2))
    run("small-model",hidden=(128,128,64))
    run("no-ranking-loss",ranking=0.0)
    groups={
        "no-human-features":("track","conflict","tracks_"),
        "no-localization-features":("pose_uncertainty","estimated_"),
        "no-history-features":("prev_","mode_","time_since","strategy_switches"),
    }
    for name,prefixes in groups.items():
        mask=np.asarray([not any(n.startswith(p) for p in prefixes) for n in FEATURE_NAMES])
        run(name,mask=mask)
    (ROOT/"results/v5/ablations.json").write_text(json.dumps(out,indent=2))
    return out


def visuals(summary,training,manifest,ablation_data):
    media=make_visuals(summary,training,ablation_data,ROOT/"media/v5")
    make_dashboard(summary,training,manifest,media,ROOT/"dashboard_v5.html")
    make_pdf(summary,training,manifest,media,
             ROOT/"Autonomous_Site_Inspection_Deployment_Simulator_v5.pdf")
    return media


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["generate","train","evaluate","run","ablate","pipeline","smoke"])
    parser.add_argument("--config",default="configs/v5.yaml")
    parser.add_argument("--checkpoint",default="checkpoints/v5/best_model.pt")
    parser.add_argument("--dataset",default="datasets/v5/shards")
    parser.add_argument("--family",default="warehouse")
    parser.add_argument("--seed",type=int,default=500000)
    parser.add_argument("--ood",action="store_true")
    args=parser.parse_args()
    if args.command=="smoke": args.config="configs/v5-smoke.yaml"
    config=load_config(ROOT/args.config)
    checkpoint=ROOT/args.checkpoint; dataset=ROOT/args.dataset
    if args.command=="generate":
        rows,manifest=generate(config,dataset); print(json.dumps({k:manifest[k] for k in ("examples","unique_environments","unique_missions","examples_per_second")},indent=2))
    elif args.command=="train":
        print(json.dumps(train(config,load_dataset(dataset),checkpoint)["metrics"]["test"],indent=2))
    elif args.command=="evaluate":
        payload,_=evaluate(config,checkpoint); print(payload["strongest_heuristic"])
    elif args.command=="ablate":
        print(json.dumps(ablations(config,load_dataset(dataset)),indent=2))
    elif args.command=="run":
        from fleet_sim.exploration import simulate_layout_mission
        from fleet_sim.v5.learned_policy import LearnedController
        from fleet_sim.v5.procedural_layouts import scenario_for
        layout,latent,cfg=scenario_for(args.family,args.seed,ood=args.ood)
        result=simulate_layout_mission(layout,latent,"learned_mlp",cfg,
                                       controller=LearnedController(str(checkpoint)))
        print(json.dumps(result.metrics,indent=2))
    else:
        rows,manifest=generate(config,dataset)
        training=train(config,rows,checkpoint)
        ablation_data=ablations(config,rows) if args.command=="pipeline" else {}
        payload,_=evaluate(config,checkpoint)
        visuals(payload["summary"],training,manifest,ablation_data)
        print(json.dumps({"examples":manifest["examples"],
                          "strongest_heuristic":payload["strongest_heuristic"],
                          "checkpoint":str(checkpoint)},indent=2))

if __name__=="__main__":
    main()
