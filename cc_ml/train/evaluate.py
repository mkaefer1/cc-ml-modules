"""Offline evaluation of a network on a dataset split (supervised: the label is the expert's decision).

The labels are mostly "keep" (about 69 %), so the mean error alone is misleading: a model that always keeps the
rate scores well on it. The metrics therefore separate the three kinds of expert decisions:

    down  label < 0   the expert cut the rate in the interval
    keep  label == 0  the expert kept it
    up    label > 0   the expert raised it

and report how often the model moves in the same direction (its output is quantized to 2^-10, so "keep" means
an output of exactly 0) and how deep its cuts are compared with the expert's.
"""
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from cc_ml.train.data import Split


def predict(model: nn.Module, x: torch.Tensor, batch: int = 65536) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(model(x[i:i + batch]).numpy())
    return np.concatenate(out).reshape(-1)


def metrics(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    err = pred - y
    down, keep, up = y < 0, y == 0, y > 0
    m: dict[str, float] = {
        "rows": float(len(y)),
        "mse": float(np.mean(err ** 2)),
        "mae": float(np.mean(np.abs(err))),
        "direction_accuracy": float(np.mean(np.sign(pred) == np.sign(y))),
    }
    for name, mask in (("down", down), ("keep", keep), ("up", up)):
        m[f"share_{name}"] = float(mask.mean())
        m[f"mae_{name}"] = float(np.mean(np.abs(err[mask]))) if mask.any() else float("nan")
    # Cuts: does the model cut when the expert does, and how deep?
    m["cut_recall"] = float(np.mean(pred[down] < 0)) if down.any() else float("nan")
    m["cut_precision"] = float(np.mean(y[pred < 0] < 0)) if (pred < 0).any() else float("nan")
    m["cut_depth_expert"] = float(np.mean(y[down])) if down.any() else float("nan")
    m["cut_depth_model"] = float(np.mean(pred[down])) if down.any() else float("nan")
    return m


def evaluate(model: nn.Module, split: Split, per_scenario: bool = False, pred: np.ndarray | None = None) -> dict[str, Any]:
    """Metrics of the model on a split; pred: the model's outputs if already computed."""
    if pred is None:
        pred = predict(model, split.x)
    y = split.y.numpy().reshape(-1)
    result: dict[str, Any] = metrics(pred, y)
    if per_scenario:
        result["scenarios"] = {
            str(s): metrics(pred[idx], y[idx])
            for s, idx in split.meta.groupby("scenario").indices.items()
        }
    return result


def table(results: dict[str, dict[str, Any]]) -> str:
    """One line per split with the main numbers."""
    cols = ["rows", "mae", "direction_accuracy", "mae_down", "mae_keep", "mae_up", "cut_recall",
            "cut_precision", "cut_depth_expert", "cut_depth_model"]
    df = pd.DataFrame({k: {c: v[c] for c in cols} for k, v in results.items()}).T
    df["rows"] = df["rows"].astype(int)
    return df.to_string(float_format=lambda v: f"{v:.4f}")
