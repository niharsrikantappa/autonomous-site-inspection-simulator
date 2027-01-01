"""Dataset loading, MLP training, ranking metrics, and baselines."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .model import AutonomyValueModel, parameter_count
from .observations import FEATURE_NAMES, FEATURE_SCHEMA_VERSION


def load_dataset(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.is_dir():
        rows = []
        for shard in sorted(path.glob("*.parquet")):
            rows += load_dataset(shard)
        for shard in sorted(path.glob("*.jsonl")):
            rows += load_dataset(shard)
        return rows
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def arrays(rows: list[dict], split: str):
    selected = [r for r in rows if r["split"] == split]
    if not selected:
        raise ValueError(f"no rows for split {split}")
    x = np.asarray([r["feature_vector"] for r in selected], dtype=np.float32)
    y = np.asarray([r["rollout_return"] for r in selected], dtype=np.float32)
    return selected, x, y


def ranking_metrics(rows: list[dict], predictions: np.ndarray) -> dict:
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["decision_id"], []).append(i)
    pair_correct = pair_total = top_correct = 0
    regrets = []
    for indices in groups.values():
        if len(indices) < 2:
            continue
        true = np.asarray([rows[i]["rollout_return"] for i in indices])
        pred = predictions[indices]
        if int(np.argmax(pred)) == int(np.argmax(true)):
            top_correct += 1
        regrets.append(float(np.max(true) - true[int(np.argmax(pred))]))
        for a in range(len(indices)):
            for b in range(a + 1, len(indices)):
                if true[a] == true[b]:
                    continue
                pair_total += 1
                pair_correct += int((pred[a]-pred[b]) * (true[a]-true[b]) > 0)
    return {
        "decision_groups": len(regrets),
        "pairwise_ranking_accuracy": pair_correct / pair_total if pair_total else None,
        "top_action_agreement": top_correct / len(regrets) if regrets else None,
        "mean_decision_regret": float(np.mean(regrets)) if regrets else None,
        "median_decision_regret": float(np.median(regrets)) if regrets else None,
    }


def _metrics(rows, y, pred):
    err = pred - y
    out = {"mae": float(np.mean(np.abs(err))),
           "rmse": float(np.sqrt(np.mean(err**2))),
           "bias": float(np.mean(err)),
           "correlation": float(np.corrcoef(y, pred)[0,1]) if np.std(pred) > 0 else None}
    out.update(ranking_metrics(rows, pred))
    for key in ("candidate_action_type", "layout_family"):
        groups = {}
        for value in sorted({str(r[key]) for r in rows}):
            idx = [i for i,r in enumerate(rows) if str(r[key]) == value]
            groups[value] = {"n": len(idx),
                             "mae": float(np.mean(np.abs(pred[idx]-y[idx])))}
        out[f"by_{key}"] = groups
    return out


def train_model(rows: list[dict], checkpoint_path: str | Path,
                epochs: int = 40, batch_size: int = 1024,
                learning_rate: float = 8e-4, weight_decay: float = 1e-4,
                ranking_weight: float = 0.35, seed: int = 20261231,
                hidden: tuple[int,int,int] = (256,256,128),
                feature_mask: np.ndarray | None = None,
                max_train_rows: int | None = None,
                label_clip: tuple[float,float] | None = None,
                clip_z: float | None = None,
                selection: str = "mse",
                payload_extra: dict | None = None) -> dict:
    import torch
    from torch import nn
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    train_rows, x_train, y_train = arrays(rows, "train")
    val_rows, x_val, y_val = arrays(rows, "validation")
    test_rows, x_test, y_test = arrays(rows, "test")
    if max_train_rows and len(train_rows) > max_train_rows:
        # Keep whole decision groups where possible by taking a prefix of
        # shuffled groups.
        rng = np.random.default_rng(seed)
        groups = {}
        for i,r in enumerate(train_rows): groups.setdefault(r["decision_id"], []).append(i)
        keys = list(groups); rng.shuffle(keys); keep=[]
        for key in keys:
            keep += groups[key]
            if len(keep) >= max_train_rows: break
        keep = np.asarray(sorted(keep))
        train_rows = [train_rows[i] for i in keep]; x_train, y_train = x_train[keep], y_train[keep]
    if feature_mask is not None:
        x_train, x_val, x_test = x_train[:,feature_mask], x_val[:,feature_mask], x_test[:,feature_mask]
        feature_names = [n for n,m in zip(FEATURE_NAMES, feature_mask) if m]
    else:
        feature_names = FEATURE_NAMES
    mean = x_train.mean(axis=0); std = x_train.std(axis=0); std[std < 1e-6] = 1.0
    def norm(x):
        z = ((x-mean)/std).astype(np.float32)
        return np.clip(z, -clip_z, clip_z) if clip_z else z
    x_train_n, x_val_n, x_test_n = norm(x_train), norm(x_val), norm(x_test)
    model = AutonomyValueModel(x_train.shape[1], *hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1,epochs))
    loss_fn = nn.HuberLoss()
    y_train_fit = np.clip(y_train, *label_clip) if label_clip else y_train
    group_ids = np.asarray([hash(r["decision_id"]) & 0x7fffffff for r in train_rows])
    sample_weights = np.asarray([float(r.get("sample_weight", 1.0)) for r in train_rows], dtype=np.float32)
    best = {"val_loss": float("inf"), "epoch": -1, "state": None}
    history = []; start = time.time(); patience = 8; bad = 0
    for epoch in range(epochs):
        model.train(); order = np.random.permutation(len(train_rows))
        epoch_loss = 0.0
        for start_idx in range(0, len(order), batch_size):
            idx = order[start_idx:start_idx+batch_size]
            xb = torch.tensor(x_train_n[idx]); yb = torch.tensor(y_train_fit[idx])
            pred = model(xb)
            wb = torch.tensor(sample_weights[idx])
            loss = (torch.nn.functional.huber_loss(pred, yb, reduction="none") * wb).sum() / wb.sum()
            if ranking_weight:
                same = torch.tensor(group_ids[idx][:,None] == group_ids[idx][None,:])
                true_diff = yb[:,None] - yb[None,:]
                pred_diff = pred[:,None] - pred[None,:]
                mask = same & (true_diff.abs() > 1e-6)
                if torch.any(mask):
                    pair_w = torch.sqrt(wb[:,None] * wb[None,:])[mask]
                    rank_loss = (torch.nn.functional.softplus(
                        -torch.sign(true_diff[mask]) * pred_diff[mask]) * pair_w).sum() / pair_w.sum()
                    loss = loss + ranking_weight * rank_loss
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            epoch_loss += float(loss.detach()) * len(idx)
        scheduler.step(); model.eval()
        with torch.no_grad():
            val_pred = model(torch.tensor(x_val_n)).numpy()
            val_mse = float(np.mean((val_pred-y_val)**2))
            if selection == "regret":
                regret = ranking_metrics(val_rows, val_pred)["mean_decision_regret"] or 0.0
                val_loss = float(regret + 0.01 * val_mse)
            else:
                val_loss = val_mse
        history.append({"epoch": epoch+1, "train_loss": epoch_loss/len(order),
                        "validation_mse": val_loss})
        if val_loss < best["val_loss"] - 1e-6:
            best = {"val_loss": val_loss, "epoch": epoch+1,
                    "state": {k:v.detach().clone() for k,v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best["state"]); model.eval()
    with torch.no_grad():
        preds = {name: model(torch.tensor(x)).numpy() for name,x in
                 (("train",x_train_n),("validation",x_val_n),("test",x_test_n))}
    checkpoint_path = Path(checkpoint_path); checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(), "input_dim": x_train.shape[1],
        "hidden": hidden, "feature_names": feature_names,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_mean": mean, "feature_std": std,
        "best_epoch": best["epoch"], "seed": seed,
        "clip_z": clip_z, "selection": selection,
        **(payload_extra or {}),
    }
    torch.save(payload, checkpoint_path)
    result = {
        "checkpoint": str(checkpoint_path), "parameters": parameter_count(model),
        "input_dim": int(x_train.shape[1]), "hidden": list(hidden),
        "best_epoch": best["epoch"], "epochs_run": len(history),
        "training_seconds": time.time()-start, "history": history,
        "train_rows": len(train_rows), "validation_rows": len(val_rows),
        "test_rows": len(test_rows),
        "metrics": {"train": _metrics(train_rows,y_train,preds["train"]),
                    "validation": _metrics(val_rows,y_val,preds["validation"]),
                    "test": _metrics(test_rows,y_test,preds["test"])},
    }
    return result


def train_non_neural(rows: list[dict]) -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    train_rows,x_train,y_train = arrays(rows,"train")
    val_rows,x_val,y_val = arrays(rows,"validation")
    test_rows,x_test,y_test = arrays(rows,"test")
    mean,std = x_train.mean(0), x_train.std(0); std[std<1e-6]=1
    out={}
    for name,model in (("ridge",Ridge(alpha=10.0)),
                       ("hist_gradient_boosting",HistGradientBoostingRegressor(
                           max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                           random_state=20261231))):
        start=time.time(); model.fit((x_train-mean)/std,y_train)
        pred=model.predict((x_test-mean)/std)
        out[name]={"training_seconds":time.time()-start,
                   "test":_metrics(test_rows,y_test,pred)}
    return out
