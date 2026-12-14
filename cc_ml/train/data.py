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

SPLITS: list[str] = ["train", "val", "test_scenario", "test_delay"]


@dataclass
class Split:
    """One split as tensors, plus the metadata of each row for per-scenario evaluation."""

    x: torch.Tensor        # (n, n_features) float32
    y: torch.Tensor        # (n, 1) float32, the label
    aux: torch.Tensor      # (n, n_aux) float32, simulation metadata for the loss only (dataset.json "aux")
    meta: pd.DataFrame     # scenario, linkDelay, run, ... per row

    def __len__(self) -> int:
        return len(self.y)


def labels(df: pd.DataFrame, label_clip: tuple[float, float]) -> np.ndarray:
    """The label y of each row: label_raw clipped to the module's action range (float32)."""
    return df["label_raw"].clip(label_clip[0], label_clip[1]).to_numpy(np.float32, copy=True)


def load_info(dataset: Path) -> dict[str, Any]:
    info: dict[str, Any] = json.loads((dataset / "dataset.json").read_text())
    return info


def split_of(manifest: pd.DataFrame, cfg: dict[str, Any]) -> pd.Series:
    """Split name per run of the manifest."""
    test_scen = set(cfg["test_scenarios"])
    test_delay = set(cfg["test_link_delays"])
    val_runs = set(cfg["val_runs"])

    def which(row: pd.Series) -> str:
        if row["scenario"] in test_scen:
            return "test_scenario"
        if row["linkDelay"] in test_delay:
            return "test_delay"
        return "val" if row["run"] in val_runs else "train"

    return manifest.apply(which, axis=1)


def load_splits(dataset: Path, split_cfg: dict[str, Any], max_rows_per_scenario: int,
                seed: int, label_clip: tuple[float, float]) -> dict[str, Split]:
    """Reads the dataset and returns the four splits, each sampled to at most max_rows_per_scenario rows per
    scenario (uniformly over that scenario's rows). label_clip: the module's action range."""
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


def describe(splits: dict[str, Split]) -> str:
    lines = []
    for name, s in splits.items():
        y = s.y.squeeze(1).numpy()
        lines.append(f"{name:14s} {len(s):9d} rows, scenarios {s.meta['scenario'].nunique():2d}, "
                     f"labels up {100 * (y > 0).mean():4.1f} % keep {100 * (y == 0).mean():4.1f} % "
                     f"down {100 * (y < 0).mean():4.1f} %")
    return "\n".join(lines)
