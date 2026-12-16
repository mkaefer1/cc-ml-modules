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


# ------------------------------------------------------------------------------------------------------------------
# Evaluation of a split
# ------------------------------------------------------------------------------------------------------------------
def evaluate(model: nn.Module, split: Split, per_scenario: bool = False, pred: np.ndarray | None = None) -> dict[str, Any]:
    """The metrics of a model on a split (see metrics), overall and optionally per scenario.

    Args:
        model: the network.
        split: the split.
        per_scenario: also compute the metrics of every scenario, under "scenarios".
        pred: the model's outputs on split.x, if already computed (saves a second pass).

    Returns:
        The metrics; with per_scenario, "scenarios" maps each scenario to its metrics.
    """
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


def metrics(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """The metrics of predictions against the expert's labels.

        rows, mse, mae            number of rows, mean squared and mean absolute error
        direction_accuracy        share of rows where model and expert move the same way (cut, keep or raise)
        share_<d>, mae_<d>        for d = down, keep, up (the expert's decision): its share of rows, and the mean
                                  absolute error on those rows
        cut_recall                on the expert's cuts: share where the model cuts too
        cut_precision             on the model's cuts: share where the expert cut too
        cut_depth_expert, _model  on the expert's cuts: mean y of the expert and of the model
    Metrics over an empty set of rows are NaN.

    Args:
        pred: the model's outputs y.
        y: the labels.

    Returns:
        Metric name -> value.
    """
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


def table(results: dict[str, dict[str, Any]]) -> str:
    """The main metrics of several splits as a text table, one line per split.

    Args:
        results: split name -> metrics (from evaluate).

    Returns:
        The table.
    """
    cols = ["rows", "mae", "direction_accuracy", "mae_down", "mae_keep", "mae_up", "cut_recall",
            "cut_precision", "cut_depth_expert", "cut_depth_model"]
    df = pd.DataFrame({k: {c: v[c] for c in cols} for k, v in results.items()}).T
    df["rows"] = df["rows"].astype(int)
    return df.to_string(float_format=lambda v: f"{v:.4f}")


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def predict(model: nn.Module, x: torch.Tensor, batch: int = 65536) -> np.ndarray:
    """The model's outputs on inputs, in evaluation mode, without gradients and in batches.

    Args:
        model: the network; switched to eval() (BatchNorm, dropout).
        x: [n, n_features] inputs.
        batch: rows per forward pass.

    Returns:
        The n outputs as a flat numpy array.
    """
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(model(x[i:i + batch]).numpy())
    return np.concatenate(out).reshape(-1)
