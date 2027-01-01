"""V5.3 ensemble fine-tuning from the V5.1 checkpoint.

Training a 109-feature model from scratch on the multi-horizon V5.3
counterfactual labels proved unstable in validation: the labels are
noisier than V5.1's and the model lost the V5.1 policy's closed-loop
competence.  The selected recipe therefore expands the V5.1 first layer
with zero-initialized trajectory-feature columns and fine-tunes only
those new columns.  Every V5.1 weight is preserved exactly; the new
features learn a residual correction on targeted trajectory data.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .model import AutonomyValueModel, parameter_count
from .training import _metrics, arrays
from .v53 import FEATURE_NAMES_V53, FEATURE_SCHEMA_VERSION_V53


def _labels(rows, y, mode):
    if mode == "raw":
        return np.clip(y, -40, 50).astype(np.float32)
    out = np.empty_like(y, dtype=np.float32)
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["decision_id"], []).append(i)
    for idx in groups.values():
        out[idx] = 8.0 + np.clip(y[idx] - np.mean(y[idx]), -30, 30)
    return out


def _train_member(rows, checkpoint_path, base_checkpoint,
                       learning_rate=5e-4, epochs=25, ranking_weight=0.75,
                       label_mode="raw", freeze="new_only", seed=20270103,
                       controller=None, sample_weights=None, save=True):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    selected = [r for r in rows if r["split"] in ("train", "validation", "test")]
    train_rows, x_train, y_train = arrays(selected, "train")
    val_rows, x_val, y_val = arrays(selected, "validation")
    test_rows, x_test, y_test = arrays(selected, "test")
    base = torch.load(base_checkpoint, map_location="cpu", weights_only=False)
    mean = np.empty(109, dtype=np.float32)
    std = np.empty(109, dtype=np.float32)
    mean[:85] = base["feature_mean"]
    std[:85] = base["feature_std"]
    mean[85:] = x_train[:, 85:].mean(0)
    std[85:] = x_train[:, 85:].std(0)
    std[std < 1e-6] = 1.0

    def norm(x):
        return np.clip(((x - mean) / std).astype(np.float32), -6, 6)

    x_train_n, x_val_n, x_test_n = norm(x_train), norm(x_val), norm(x_test)
    y_fit = _labels(train_rows, y_train, label_mode)
    model = AutonomyValueModel(109, 256, 256, 128)
    state = model.state_dict()
    for key, value in base["model_state"].items():
        if key == "network.0.weight":
            expanded = torch.zeros_like(state[key])
            expanded[:, :85] = value
            state[key] = expanded
        else:
            state[key] = value.clone()
    model.load_state_dict(state)
    if freeze == "new_only":
        for name, param in model.named_parameters():
            param.requires_grad = name == "network.0.weight"
        mask = torch.zeros_like(model.network[0].weight)
        mask[:, 85:] = 1
        model.network[0].weight.register_hook(lambda grad: grad * mask)
    elif freeze == "first_last":
        for name, param in model.named_parameters():
            param.requires_grad = name in (
                "network.0.weight", "network.0.bias",
                "network.7.weight", "network.7.bias")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs))
    group_ids = np.asarray(
        [hash(r["decision_id"]) & 0x7fffffff for r in train_rows])
    best = {"score": float("inf"), "epoch": -1, "state": None}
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
            wb = torch.tensor(sample_weights[idx]) if sample_weights is not None else torch.ones(len(idx))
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
        history.append({
            "epoch": epoch + 1,
            "train_loss": total / len(order),
            "validation_mse": score,
            "validation_regret": val_metrics["mean_decision_regret"],
            "validation_ranking": val_metrics["pairwise_ranking_accuracy"],
        })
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
    with torch.no_grad():
        preds = {name: model(torch.tensor(x)).numpy() for name, x in (
            ("train", x_train_n), ("validation", x_val_n),
            ("test", x_test_n))}
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "input_dim": 109,
        "hidden": (256, 256, 128),
        "feature_names": FEATURE_NAMES_V53,
        "feature_schema_version": FEATURE_SCHEMA_VERSION_V53,
        "feature_mean": mean,
        "feature_std": std,
        "best_epoch": best["epoch"],
        "seed": seed,
        "clip_z": 6.0,
        "selection": "regret",
        "version": "v5.3",
        "controller": controller or {
            "wait_penalty": 0.75, "congestion_penalty": 0.75,
            "reroute_bonus": 0.35, "fallback_z": 50.0},
        "reward_weights": "v5.3-multi-horizon-denoised",
        "initialization": "v5.1-expanded-zero-trajectory",
        "label_mode": label_mode,
        "freeze": freeze,
    }
    if save:
        torch.save(payload, checkpoint_path)
    return {
        "_payload": payload,
        "checkpoint": str(checkpoint_path),
        "parameters": parameter_count(model),
        "input_dim": 109,
        "hidden": [256, 256, 128],
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "training_seconds": time.time() - start,
        "history": history,
        "train_rows": len(train_rows),
        "validation_rows": len(val_rows),
        "test_rows": len(test_rows),
        "metrics": {
            "train": _metrics(train_rows, y_train, preds["train"]),
            "validation": _metrics(val_rows, y_val, preds["validation"]),
            "test": _metrics(test_rows, y_test, preds["test"]),
        },
        "initialization": "v5.1-expanded-zero-trajectory",
        "label_mode": label_mode,
        "freeze": freeze,
        "learning_rate": learning_rate,
        "ranking_weight": ranking_weight,
    }


def train_ensemble_v53(rows, checkpoint_path, base_checkpoint,
                       learning_rate=5e-4, epochs=25, ranking_weight=0.75,
                       label_mode="raw", freeze="new_only", seed=20270103,
                       controller=None, members=3):
    """Train bootstrap ensemble members; payload stores all states.

    Members share the V5.1 initialization and frozen champion weights.
    Diversity comes from decision-group bootstrap weights and data order,
    so disagreement is a usable uncertainty signal without discarding
    the champion policy.
    """
    import torch
    selected = [r for r in rows if r["split"] in ("train", "validation", "test")]
    train_rows, _, _ = arrays(selected, "train")
    groups = {}
    for i, row in enumerate(train_rows):
        groups.setdefault(row["decision_id"], []).append(i)
    group_keys = list(groups)
    member_results, states = [], []
    start = time.time()
    for member in range(int(members)):
        rng = np.random.default_rng(seed + 101 * member)
        weights = np.zeros(len(train_rows), dtype=np.float32)
        for key in rng.choice(group_keys, size=len(group_keys), replace=True):
            weights[groups[key]] += 1.0
        result = _train_member(
            rows, checkpoint_path, base_checkpoint,
            learning_rate=learning_rate, epochs=epochs,
            ranking_weight=ranking_weight, label_mode=label_mode,
            freeze=freeze, seed=seed + 101 * member,
            controller=controller, sample_weights=weights, save=False)
        payload = result.pop("_payload")
        states.append(payload["model_state"])
        member_results.append(result)
    # Ensemble metrics on validation/test from member predictions are
    # recomputed by loading states into models.
    from .model import AutonomyValueModel
    mean, std = payload["feature_mean"], payload["feature_std"]
    metrics = {}
    for split in ("train", "validation", "test"):
        split_rows, x, y = arrays(selected, split)
        z = np.clip(((x - mean) / std).astype(np.float32), -6, 6)
        preds = []
        for state in states:
            model = AutonomyValueModel(109, 256, 256, 128)
            model.load_state_dict(state); model.eval()
            with torch.no_grad():
                preds.append(model(torch.tensor(z)).numpy())
        metrics[split] = _metrics(split_rows, y, np.mean(preds, axis=0))
        metrics[split]["mean_member_disagreement"] = float(
            np.mean(np.std(preds, axis=0)))
    payload["ensemble_states"] = states
    payload["ensemble_members"] = int(members)
    payload["model_state"] = states[0]
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, checkpoint_path)
    result = dict(member_results[0])
    result.update({
        "checkpoint": str(checkpoint_path),
        "training_seconds": time.time() - start,
        "metrics": metrics,
        "ensemble_members": int(members),
        "member_best_epochs": [r["best_epoch"] for r in member_results],
        "member_validation": [r["metrics"]["validation"] for r in member_results],
    })
    return result
