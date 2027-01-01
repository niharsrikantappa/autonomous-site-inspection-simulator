"""V5 charts, dashboard, and PDF."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .procedural_layouts import generate_layout

LABELS={"nearest_wait":"Nearest + wait","info_reroute":"Max info + reroute",
        "risk_adaptive":"Risk-aware","hybrid":"Hybrid","learned_mlp":"Learned MLP"}
COLORS={"nearest_wait":"#4C78A8","info_reroute":"#F58518","risk_adaptive":"#54A24B",
        "hybrid":"#B279A2","learned_mlp":"#E45756"}


def _save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.tight_layout(); fig.savefig(path,dpi=180); plt.close(fig)


def make_visuals(summary: dict, training: dict, ablations: dict,
                 out_dir: Path) -> list[Path]:
    paths=[]
    suite="procedural_id" if "procedural_id" in summary else next(iter(summary))
    policies=[p for p in LABELS if p in summary[suite]]
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,key,title in zip(axes,["utility","distance_m","yield_wait_min"],
                            ["Mission utility","Distance (m)","Yield wait (min)"]):
        vals=[summary[suite][p][key] for p in policies]
        ax.bar([LABELS[p] for p in policies],vals,color=[COLORS[p] for p in policies])
        ax.set_title(title); ax.tick_params(axis="x",rotation=25)
        for tick in ax.get_xticklabels(): tick.set_ha("right")
    fig.suptitle(f"Closed-loop comparison: {suite}")
    p=out_dir/"policy-comparison.png"; _save(fig,p); paths.append(p)

    fig,ax=plt.subplots(figsize=(7,5))
    for policy in policies:
        e=summary[suite][policy]
        ax.scatter(e["distance_m"],e["yield_wait_min"],s=130,color=COLORS[policy],label=LABELS[policy])
        ax.annotate(LABELS[policy],(e["distance_m"],e["yield_wait_min"]),xytext=(5,5),textcoords="offset points")
    ax.set_xlabel("Mean distance travelled (m)"); ax.set_ylabel("Mean yield wait (min)")
    ax.set_title("Distance / wait frontier (lower-left is better)"); ax.grid(alpha=.25)
    p=out_dir/"distance-wait-frontier.png"; _save(fig,p); paths.append(p)

    suites=[s for s in summary if "learned_mlp" in summary[s]]
    fig,ax=plt.subplots(figsize=(11,4.5))
    x=np.arange(len(suites)); width=.16
    for i,policy in enumerate(policies):
        vals=[summary[s].get(policy,{}).get("utility",np.nan) for s in suites]
        ax.bar(x+(i-2)*width,vals,width,label=LABELS[policy],color=COLORS[policy])
    ax.set_xticks(x); ax.set_xticklabels(suites,rotation=25,ha="right")
    ax.set_ylabel("Mean mission utility"); ax.set_title("Generalization and stress suites"); ax.legend(ncol=3)
    p=out_dir/"generalization.png"; _save(fig,p); paths.append(p)

    history=training.get("history",[])
    if history:
        fig,ax=plt.subplots(figsize=(7,4.5))
        ax.plot([h["epoch"] for h in history],[h["train_loss"] for h in history],label="Train")
        ax.plot([h["epoch"] for h in history],[h["validation_mse"] for h in history],label="Validation MSE")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("MLP training"); ax.legend(); ax.grid(alpha=.25)
        p=out_dir/"training-curves.png"; _save(fig,p); paths.append(p)

    if ablations:
        names=list(ablations); vals=[ablations[n].get("test",{}).get("pairwise_ranking_accuracy") or 0 for n in names]
        fig,ax=plt.subplots(figsize=(9,4.5)); ax.barh(names,vals,color="#4C78A8")
        ax.set_xlim(0,1); ax.set_xlabel("Held-out pairwise ranking accuracy"); ax.set_title("Ablations")
        p=out_dir/"ablations.png"; _save(fig,p); paths.append(p)

    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    for ax,family in zip(axes,["warehouse","construction","industrial"]):
        layout=generate_layout(family,500000)
        grid=np.zeros((56,84)); 
        for x,y in layout.blocked: grid[y,x]=1
        ax.imshow(grid,origin="lower",cmap="Greys")
        ax.scatter([n.cell[0] for n in layout.checkpoints],[n.cell[1] for n in layout.checkpoints],s=18,color="#E45756")
        ax.scatter([layout.docks[0].cell[0]],[layout.docks[0].cell[1]],s=55,color="#54A24B",marker="s")
        ax.set_title(f"Procedural {family}"); ax.set_xticks([]); ax.set_yticks([])
    p=out_dir/"procedural-layouts.png"; _save(fig,p); paths.append(p)
    return paths


def make_dashboard(summary,training,manifest,media_paths,path:Path):
    images=""
    for media in media_paths:
        encoded=base64.b64encode(media.read_bytes()).decode()
        images+=f'<section><h2>{media.stem.replace("-"," ").title()}</h2><img src="data:image/png;base64,{encoded}"></section>'
    rows=""
    for suite,policies in summary.items():
        for policy,e in policies.items():
            rows+=f"<tr><td>{suite}</td><td>{LABELS.get(policy,policy)}</td><td>{e['missions']}</td><td>{e['utility']:.1f}</td><td>{e['coverage_final']:.1%}</td><td>{e['checkpoints_inspected']:.1f}</td><td>{e['distance_m']:.0f}</td><td>{e['yield_wait_min']:.1f}</td><td>{e['collisions']:.3f}</td><td>{e['safety_gate_pass']:.1%}</td></tr>"
    html=f"""<!doctype html><html><head><meta charset=utf-8><title>Simulation V5 Dashboard</title>
<style>body{{font-family:Arial,sans-serif;margin:32px;color:#17202a;background:#f7f8fa}}section{{background:white;padding:18px;margin:18px 0;border-radius:10px}}img{{max-width:100%}}table{{border-collapse:collapse;width:100%}}th,td{{border-bottom:1px solid #ddd;padding:7px;text-align:right}}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}</style></head><body>
<h1>Simulation V5: Learned Adaptive Autonomy</h1>
<p>Dataset: {manifest.get('examples',0):,} counterfactual examples from {manifest.get('unique_environments',0):,} environments and {manifest.get('unique_missions',0):,} missions. Model parameters: {training.get('parameters',0):,}. Safety is a hard gate; zero observed collisions is not proof of zero risk.</p>
<section><h2>Closed-loop results</h2><table><tr><th>Suite</th><th>Policy</th><th>Missions</th><th>Utility</th><th>Coverage</th><th>Inspected</th><th>Distance m</th><th>Wait min</th><th>Collisions/mission</th><th>Safety pass</th></tr>{rows}</table></section>
{images}</body></html>"""
    path.write_text(html)


def make_pdf(summary,training,manifest,media_paths,path:Path):
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(path) as pdf:
        fig,ax=plt.subplots(figsize=(11,8.5)); ax.axis("off")
        suite="procedural_id" if "procedural_id" in summary else next(iter(summary))
        lines=["Simulation V5: Learned Adaptive Autonomy","",
               f"Dataset: {manifest.get('examples',0):,} examples, {manifest.get('unique_environments',0):,} environments, {manifest.get('counterfactual_rollouts',0):,} rollouts",
               f"Model: {training.get('input_dim')} -> {' -> '.join(map(str,training.get('hidden',[])))} -> 1 ({training.get('parameters',0):,} parameters)",""]
        for policy,e in summary[suite].items():
            lines.append(f"{LABELS.get(policy,policy)}: utility {e['utility']:.1f}, coverage {e['coverage_final']:.1%}, inspected {e['checkpoints_inspected']:.1f}, distance {e['distance_m']:.0f}m, wait {e['yield_wait_min']:.1f}min, collisions/mission {e['collisions']:.3f}")
        lines += ["","Safety remains an independent hard gate. Simulation results do not establish field readiness."]
        ax.text(.05,.95,"\n".join(lines),va="top",fontsize=12,wrap=True)
        pdf.savefig(fig); plt.close(fig)
        for media in media_paths:
            fig,ax=plt.subplots(figsize=(11,8.5)); ax.axis("off")
            ax.imshow(plt.imread(media)); ax.set_title(media.stem.replace("-"," ").title())
            pdf.savefig(fig); plt.close(fig)
