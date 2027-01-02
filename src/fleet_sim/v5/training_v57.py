"""V5.7 training on closed-loop V5.5/V5.4 counterfactuals.

Each ensemble member starts from the corresponding V5.5 member.
Conservative fine-tuning, decision-group bootstrap, hard-state sample
weights, optional low-weight V5.3 replay, and optional L2-SP anchoring
to the champion weights limit the instability seen in V5.6.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .model import AutonomyValueModel, parameter_count
from .training import _metrics, arrays
from .v53 import FEATURE_NAMES_V53, FEATURE_SCHEMA_VERSION_V53
from .v57 import V57_LABEL_DELTAS


def relabel_rows(rows, distance_extra=None, deferral_extra=None,
                 wait_extra=None, inspection_extra=None,
                 coverage_extra=None, anchor_weight=0.0, hard_weight=1.0):
    d = V57_LABEL_DELTAS["distance_m_extra"] if distance_extra is None else distance_extra
    f = V57_LABEL_DELTAS["deferral_extra"] if deferral_extra is None else deferral_extra
    w = V57_LABEL_DELTAS["wait_min_extra"] if wait_extra is None else wait_extra
    ins = V57_LABEL_DELTAS["inspection_extra"] if inspection_extra is None else inspection_extra
    cov = V57_LABEL_DELTAS["coverage_m2_extra"] if coverage_extra is None else coverage_extra
    out = []
    for row in rows:
        r = dict(row)
        r["rollout_return"] = float(
            row["rollout_return"]
            - d * float(row.get("distance_traveled_m") or 0.0)
            - f * float(row.get("deferral_delta") or 0)
            - w * float(row.get("waiting_time_min") or 0.0)
            + ins * float(row.get("priority_weighted_inspection_delta") or 0.0)
            + cov * float(row.get("coverage_delta_m2") or 0.0))
        r["source_dataset"] = "v5.7-closed-loop"
        out.append(r)
    return out


def _train_member(rows, init_state, mean, std, learning_rate=2.5e-4,
                  epochs=25, ranking_weight=0.75, seed=20270107,
                  sample_weights=None, freeze="first_last", anchor_weight=0.0):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    selected = [r for r in rows if r["split"] in ("train", "validation", "test")]
    train_rows, x_train, y_train = arrays(selected, "train")
    val_rows, x_val, y_val = arrays(selected, "validation")
    test_rows, x_test, y_test = arrays(selected, "test")

    def norm(x):
        return np.clip(((x - mean) / std).astype(np.float32), -6, 6)

    x_train_n, x_val_n, x_test_n = norm(x_train), norm(x_val), norm(x_test)
    y_fit = np.clip(y_train, -40, 50).astype(np.float32)
    model = AutonomyValueModel(109, 256, 256, 128)
    model.load_state_dict({k: v.clone() for k, v in init_state.items()})
    if freeze == "first_last":
        for name, param in model.named_parameters():
            param.requires_grad = name in (
                "network.0.weight", "network.0.bias",
                "network.7.weight", "network.7.bias")
    elif freeze == "last_only":
        for name, param in model.named_parameters():
            param.requires_grad = name in ("network.7.weight", "network.7.bias")
    elif freeze == "all":
        for param in model.parameters():
            param.requires_grad = True
    anchor = {name: value.detach().clone() for name, value in init_state.items()}
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs))
    group_ids = np.asarray(
        [hash(r["decision_id"]) & 0x7fffffff for r in train_rows])
    best = {"score": float("inf"), "epoch": 0,
            "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
    history, bad, start = [], 0, time.time()
    for epoch in range(epochs):
        model.train()
        order = np.random.permutation(len(train_rows))
        total = 0.0
        for start_idx in range(0, len(order), 512):
            idx = order[start_idx:start_idx + 512]
            xb = torch.tensor(x_train_n[idx])
            yb = torch.tensor(y_fit[idx])
            pred = model(xb)
            wb = (torch.tensor(sample_weights[idx])
                  if sample_weights is not None else torch.ones(len(idx)))
            loss = (nn.functional.huber_loss(pred, yb, reduction="none") * wb).sum() / wb.sum()
            if ranking_weight:
                same = torch.tensor(
                    group_ids[idx][:, None] == group_ids[idx][None, :])
                true_diff = yb[:, None] - yb[None, :]
                pred_diff = pred[:, None] - pred[None, :]
                pair_mask = same & (true_diff.abs() > 1e-6)
                if torch.any(pair_mask):
                    loss = loss + ranking_weight * nn.functional.softplus(
                        -torch.sign(true_diff[pair_mask])
                        * pred_diff[pair_mask]).mean()
            if anchor_weight:
                anchor_loss = sum(
                    ((param - anchor[name]) ** 2).sum()
                    for name, param in model.named_parameters()
                    if param.requires_grad)
                loss = loss + anchor_weight * anchor_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(torch.tensor(x_val_n)).numpy()
        val_metrics = _metrics(val_rows, y_val, val_pred)
        score = (val_metrics["mean_decision_regret"]
                 + 2.0 * (1.0 - val_metrics["pairwise_ranking_accuracy"])
                 + 0.01 * val_metrics["mae"])
        history.append({"epoch": epoch + 1,
                        "train_loss": total / len(order),
                        "validation_mse": score,
                        "validation_regret": val_metrics["mean_decision_regret"],
                        "validation_ranking": val_metrics["pairwise_ranking_accuracy"]})
        if score < best["score"] - 1e-6:
            best = {"score": score, "epoch": epoch + 1,
                    "state": {k: v.detach().clone()
                              for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= 8:
                break
    model.load_state_dict(best["state"])
    model.eval()
    return {"state": best["state"], "best_epoch": best["epoch"],
            "history": history, "training_seconds": time.time() - start,
            "parameters": parameter_count(model)}


def train_ensemble_v57(rows, checkpoint_path, base_checkpoint,
                       learning_rate=2.5e-4, epochs=25, ranking_weight=0.75,
                       seed=20270107, controller=None, freeze="first_last",
                       distance_extra=None, deferral_extra=None,
                       wait_extra=None, inspection_extra=None,
                       coverage_extra=None, anchor_weight=0.0, hard_weight=1.0):
    import torch

    rows = relabel_rows(rows, distance_extra, deferral_extra, wait_extra,
                        inspection_extra, coverage_extra)
    base = torch.load(base_checkpoint, map_location="cpu", weights_only=False)
    mean, std = base["feature_mean"], base["feature_std"]
    init_states = base.get("ensemble_states") or [base["model_state"]]
    selected = [r for r in rows if r["split"] in ("train", "validation", "test")]
    train_rows, _, _ = arrays(selected, "train")
    groups = {}
    for i, row in enumerate(train_rows):
        groups.setdefault(row["decision_id"], []).append(i)
    group_keys = list(groups)
    states, member_results = [], []
    start = time.time()
    for member, init_state in enumerate(init_states):
        rng = np.random.default_rng(seed + 101 * member)
        weights = np.zeros(len(train_rows), dtype=np.float32)
        for key in rng.choice(group_keys, size=len(group_keys), replace=True):
            weights[groups[key]] += 1.0
        row_weights = np.asarray([
            float(r.get("sample_weight", 1.0))
            * (hard_weight if r.get("hard_state") else 1.0)
            for r in train_rows], dtype=np.float32)
        weights = weights * row_weights
        result = _train_member(
            rows, init_state, mean, std, learning_rate=learning_rate,
            epochs=epochs, ranking_weight=ranking_weight,
            seed=seed + 101 * member, sample_weights=weights, freeze=freeze,
            anchor_weight=anchor_weight)
        states.append(result.pop("state"))
        member_results.append(result)
    metrics = {}
    for split in ("train", "validation", "test"):
        split_rows, x, y = arrays(selected, split)
        z = np.clip(((x - mean) / std).astype(np.float32), -6, 6)
        preds = []
        for state in states:
            model = AutonomyValueModel(109, 256, 256, 128)
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                preds.append(model(torch.tensor(z)).numpy())
        metrics[split] = _metrics(split_rows, y, np.mean(preds, axis=0))
        metrics[split]["mean_member_disagreement"] = float(
            np.mean(np.std(preds, axis=0)))
    payload = {
        "model_state": states[0],
        "ensemble_states": states,
        "ensemble_members": len(states),
        "input_dim": 109,
        "hidden": (256, 256, 128),
        "feature_names": FEATURE_NAMES_V53,
        "feature_schema_version": FEATURE_SCHEMA_VERSION_V53,
        "feature_mean": mean,
        "feature_std": std,
        "best_epoch": member_results[0]["best_epoch"],
        "seed": seed,
        "clip_z": 6.0,
        "selection": "regret",
        "version": "v5.7",
        "controller": controller or {},
        "reward_weights": "v5.7-closed-loop-balanced",
        "initialization": "v5.5-ensemble",
        "label_deltas": {
            "distance_m_extra": (V57_LABEL_DELTAS["distance_m_extra"]
                                 if distance_extra is None else distance_extra),
            "deferral_extra": (V57_LABEL_DELTAS["deferral_extra"]
                               if deferral_extra is None else deferral_extra),
            "wait_min_extra": (V57_LABEL_DELTAS["wait_min_extra"]
                               if wait_extra is None else wait_extra),
            "inspection_extra": (V57_LABEL_DELTAS["inspection_extra"]
                                 if inspection_extra is None else inspection_extra),
            "coverage_m2_extra": (V57_LABEL_DELTAS["coverage_m2_extra"]
                                  if coverage_extra is None else coverage_extra),
        },
        "freeze": freeze,
        "anchor_weight": anchor_weight,
        "hard_weight": hard_weight,
    }
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, checkpoint_path)
    return {
        "checkpoint": str(checkpoint_path),
        "parameters": member_results[0]["parameters"],
        "input_dim": 109,
        "hidden": [256, 256, 128],
        "best_epoch": member_results[0]["best_epoch"],
        "member_best_epochs": [r["best_epoch"] for r in member_results],
        "epochs_run": len(member_results[0]["history"]),
        "history": member_results[0]["history"],
        "training_seconds": time.time() - start,
        "train_rows": len(train_rows),
        "metrics": metrics,
        "ensemble_members": len(states),
        "initialization": "v5.5-ensemble",
        "freeze": freeze,
        "anchor_weight": anchor_weight,
        "hard_weight": hard_weight,
        "learning_rate": learning_rate,
        "ranking_weight": ranking_weight,
        "label_deltas": payload["label_deltas"],
    }
