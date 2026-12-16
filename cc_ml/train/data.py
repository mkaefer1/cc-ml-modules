"""Loading a dataset for supervised training: splits, per-scenario sampling, tensors.

The dataset (ccml dataset, cc_ml/dataset/build.py) has one Parquet file per ns-3 run and one row per inference point:
run metadata, the features (exact values of the ap_fixed<16,1> model inputs) and label_raw = log2(expert rate at the
next inference point / expert rate now). The label y is label_raw clipped to the module's action range.

Splits are by run, never by row (neighbouring rows of a flow are almost identical):
    train         training scenarios and link delays, seeds not in val_runs
    val           training scenarios and link delays, seeds in val_runs
    test_scenario held-out scenarios (all link delays, all seeds)
    test_delay    held-out link delays of the training scenarios (all seeds)
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


# ------------------------------------------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------------------------------------------
# The splits, in the order they are loaded and reported (see the module docstring).
SPLITS: list[str] = ["train", "val", "test_scenario", "test_delay"]


# ------------------------------------------------------------------------------------------------------------------
# Types
# ------------------------------------------------------------------------------------------------------------------
@dataclass
class Split:
    """One split of the dataset as tensors, with each row's metadata.

    x, y and aux are aligned row by row, and so is meta, which evaluation and plots use to group the rows by scenario
    or to find a flow again in the dataset (run_id, flow_num, time_ns). len(split) is the number of rows.
    """

    x: torch.Tensor        # (n, n_features) float32
    y: torch.Tensor        # (n, 1) float32, the label
    aux: torch.Tensor      # (n, n_aux) float32, simulation metadata for the loss only (dataset.json "aux")
    meta: pd.DataFrame     # scenario, linkDelay, run, ... per row

    def __len__(self) -> int:
        return len(self.y)


# ------------------------------------------------------------------------------------------------------------------
# Loading the splits
# ------------------------------------------------------------------------------------------------------------------
def load_splits(dataset: Path, split_cfg: dict[str, Any], max_rows_per_scenario: int,
                seed: int, label_clip: tuple[float, float]) -> dict[str, Split]:
    """Reads a dataset and returns its splits as tensors, each sampled to at most a number of rows per scenario.

    Runs are assigned to splits by split_of; runs that did not finish "ok" are skipped. Within a split, each
    scenario's rows are sampled uniformly without replacement down to max_rows_per_scenario, so long scenarios do
    not dominate the training. A split without runs is left out of the result.

    Args:
        dataset: the dataset folder (dataset.json, manifest.csv, <run id>.parquet).
        split_cfg: the [split] table of train.toml: test_scenarios, test_link_delays, val_runs.
        max_rows_per_scenario: the cap per scenario and split.
        seed: seed of the sampling.
        label_clip: the module's action range; the labels are clipped to it (see labels).

    Returns:
        Split name -> Split, for the splits that have runs.

    Raises:
        ValueError: if the dataset has no AUX columns (built by an older ccml dataset).
    """
    info = load_info(dataset)
    features: list[str] = info["features"]
    aux: list[str] = info.get("aux", [])
    if not aux:
        raise ValueError(f"{dataset} has no aux columns (loss metadata): rebuild it with ccml dataset")
    manifest = pd.read_csv(dataset / "manifest.csv")
    manifest = manifest[manifest["status"] == "ok"].copy()
    manifest["split"] = split_of(manifest, split_cfg)
    rng = np.random.default_rng(seed)

    splits: dict[str, Split] = {}
    for name in SPLITS:
        runs = manifest[manifest["split"] == name]
        parts = []
        for scenario, group in runs.groupby("scenario"):
            df = pd.concat([pd.read_parquet(dataset / f"{r}.parquet") for r in group["run_id"]], ignore_index=True)
            if len(df) > max_rows_per_scenario:
                df = df.iloc[rng.choice(len(df), max_rows_per_scenario, replace=False)]
            parts.append(df)
        if not parts:
            continue
        df = pd.concat(parts, ignore_index=True)
        splits[name] = Split(
            x=torch.from_numpy(df[features].to_numpy(np.float32, copy=True)),
            y=torch.from_numpy(labels(df, label_clip)).unsqueeze(1),
            aux=torch.from_numpy(df[aux].to_numpy(np.float32, copy=True)),
            meta=df[["run_id", "scenario", "linkDelay", "kmin", "run", "flow_num", "time_ns", "rate_bps"]]
            .reset_index(drop=True),
        )
    return splits


def split_of(manifest: pd.DataFrame, cfg: dict[str, Any]) -> pd.Series:
    """The split of every run of the manifest.

    Held-out scenarios come first: a run of a held-out scenario is test_scenario whatever its link delay. Then
    held-out link delays (test_delay), then the seed decides between val (seeds in val_runs) and train.

    Args:
        manifest: the dataset's manifest (columns scenario, linkDelay, run).
        cfg: the [split] table of train.toml.

    Returns:
        The split name per manifest row.
    """
    test_scen = set(cfg["test_scenarios"])
    test_delay = set(cfg["test_link_delays"])
    val_runs = set(cfg["val_runs"])

    def which(row: pd.Series) -> str:
        """The split of one manifest row."""
        if row["scenario"] in test_scen:
            return "test_scenario"
        if row["linkDelay"] in test_delay:
            return "test_delay"
        return "val" if row["run"] in val_runs else "train"

    return manifest.apply(which, axis=1)


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def labels(df: pd.DataFrame, label_clip: tuple[float, float]) -> np.ndarray:
    """The label y of each row: label_raw clipped to the module's action range.

    The expert can change its rate by more than the module may per inference point; clipping keeps the label
    reachable for the network, whose output is limited to the same range by the rate integrator.

    Args:
        df: dataset rows (label_raw).
        label_clip: (action_min, action_max).

    Returns:
        The labels as float32.
    """
    return df["label_raw"].clip(label_clip[0], label_clip[1]).to_numpy(np.float32, copy=True)


def load_info(dataset: Path) -> dict[str, Any]:
    """Reads the dataset's description dataset.json (feature names, AUX columns, label definition, ...)."""
    info: dict[str, Any] = json.loads((dataset / "dataset.json").read_text())
    return info


def describe(splits: dict[str, Split]) -> str:
    """A text table of the splits for the console: rows, scenarios and the shares of up, keep and down labels."""
    lines = []
    for name, s in splits.items():
        y = s.y.squeeze(1).numpy()
        lines.append(f"{name:14s} {len(s):9d} rows, scenarios {s.meta['scenario'].nunique():2d}, "
                     f"labels up {100 * (y > 0).mean():4.1f} % keep {100 * (y == 0).mean():4.1f} % "
                     f"down {100 * (y < 0).mean():4.1f} %")
    return "\n".join(lines)
