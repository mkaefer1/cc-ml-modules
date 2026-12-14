"""ccml dataset: build the imitation-learning dataset of a module's feature set from an ns-3 sweep (DCQCN as the
expert).

    ccml dataset ml_general out/ns3/dcqcn_base
    ccml dataset ml_general out/ns3/dcqcn_base --limit 5

For every run of the sweep, the sender-side events of each flow are replayed in time order through the module's
feature set (include/cc_ml/features/<set>.hpp, compiled with g++ into replay_main.hpp), which writes the feature
vector at every inference point. The label of a point is what the expert did over the following interval:

    label_raw = log2(expert rate at the next inference point / expert rate at this point)

Training clips it to the module's action range (module.toml), so the dataset belongs to the feature set, not to a
module: every module with the same feature set uses it.

Besides the features (model inputs), every row carries simulation metadata that only losses and rewards use (AUX
columns, never a model input): the flow's seniority (share of its bytes acknowledged), the RTT ratio (latest RTT /
the run's base RTT), and the ECN echo of the current ACK and of the last 8 ACKs.

Output (out/datasets/<feature set>/<sweep>/):
    <run id>.parquet   one row per inference point: run metadata, flow, time, rate, features, label_raw, AUX
    manifest.csv       one line per run: rows, label statistics
    dataset.json       feature names, label definition, parameters (read by training)

See wiki/data-generation.md.
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cc_ml.dataset.replay import EVENT_DTYPE, KIND, Replay, compile_replay
from cc_ml.module import Module
from cc_ml.paths import dataset_dir, out_dir

# Simulation metadata for losses and rewards (not model inputs)
AUX: list[str] = [
    "seniority",      # bytes acknowledged / flow size, in [0, 1] (ACKs so far x payload)
    "rtt_ratio",      # latest valid RTT / the run's base RTT (smallest valid RTT of the run)
    "ecn_curr",       # ECN echo of the ACK at this inference point (0/1)
    "ecn_sum8",       # ECN echoes among the last 8 ACKs of the flow, this one included (0..8)
]
PAYLOAD_BYTES = 4096
ECN_WINDOW = 8
RUN_COLUMNS = ["scenario", "linkDelay", "kmin", "kmax", "pmax", "run"]


def add_loss_metadata(df: pd.DataFrame, pk: pd.DataFrame) -> None:
    """Adds the AUX columns to the inference points df (in place), from the run's sender-side rows pk."""
    acks = pk[pk["event"] == "ACK"]
    t = acks["time_ns"].to_numpy(np.int64)
    rtt = acks["curr_rtt"].to_numpy(np.float64)
    valid = (rtt > 0) & (rtt < t)          # ns-3 reports the absolute time when it lacks the send time
    base_rtt = rtt[valid].min() if valid.any() else np.nan
    rtt[~valid] = np.nan
    ecn = acks["ecn"].to_numpy(np.int64)
    sizes = pk[pk["event"] == "DATA_TX"].groupby("flow_num")["flow_size"].first()
    ack_rows = acks.groupby("flow_num", sort=False).indices

    aux = {c: np.full(len(df), np.nan) for c in AUX}
    times = df["time_ns"].to_numpy(np.int64)
    for flow, idx in df.groupby("flow_num", sort=False).indices.items():
        rows = ack_rows.get(flow)
        if rows is None:
            continue
        ft, fe = t[rows], ecn[rows]
        fr = pd.Series(rtt[rows]).ffill().to_numpy()                  # latest valid RTT up to each ACK
        j = np.searchsorted(ft, times[idx], side="right") - 1        # the ACK at (or before) the point
        j = np.clip(j, 0, len(ft) - 1)
        cum = np.concatenate([[0], np.cumsum(fe)])
        aux["ecn_curr"][idx] = fe[j]
        aux["ecn_sum8"][idx] = cum[j + 1] - cum[np.maximum(j + 1 - ECN_WINDOW, 0)]
        aux["rtt_ratio"][idx] = fr[j] / base_rtt
        size = sizes.get(flow, np.nan)
        aux["seniority"][idx] = np.clip((j + 1) * PAYLOAD_BYTES / size, 0.0, 1.0) if size > 0 else np.nan
    for c in AUX:
        df[c] = aux[c].astype(np.float32)


def build_run(run_dir: Path, replay: Replay, out: Path) -> dict[str, Any]:
    """Replays one run and writes <out>/<run id>.parquet. Returns the manifest line."""
    meta = json.loads((run_dir / "summary.json").read_text())
    pk = pd.read_parquet(run_dir / "packets.parquet",
                         columns=["time_ns", "flow_num", "event", "ecn", "curr_rtt", "rate_bps", "flow_size"])
    pk = pk[pk["event"].isin(list(KIND))]
    pk = pk.sort_values("time_ns", kind="stable")

    ev = np.empty(len(pk), dtype=EVENT_DTYPE)
    ev["time_ns"] = pk["time_ns"].to_numpy(np.int64)
    ev["flow"] = pk["flow_num"].to_numpy(np.uint64)
    ev["kind"] = pk["event"].map(KIND).to_numpy(np.int32)
    ev["ece"] = pk["ecn"].to_numpy(np.int32)
    ev["rtt_ns"] = pk["curr_rtt"].to_numpy(np.int64)
    ev["rate_bps"] = pk["rate_bps"].to_numpy(np.int64)

    try:
        pts = replay.run(ev, out, run_dir.name)
    except RuntimeError as e:
        return {"run_id": run_dir.name, "status": f"replay failed: {e}"}

    df = pd.DataFrame({"flow_num": pts["flow"], "time_ns": pts["time_ns"], "rate_bps": pts["rate_bps"]})
    for k, name in enumerate(replay.features):
        df[name] = (pts["x"][:, k] / 32768.0).astype(np.float32)
    # Label: what the expert did until the next inference point of the same flow
    grp = df.groupby("flow_num", sort=False)
    next_rate = grp["rate_bps"].shift(-1)
    df["dt_next_ns"] = grp["time_ns"].shift(-1) - df["time_ns"]
    df["label_raw"] = np.log2(next_rate / df["rate_bps"]).astype(np.float32)
    df = df[next_rate.notna() & (df["rate_bps"] > 0)].copy()   # the last point of a flow has no label
    add_loss_metadata(df, pk)
    df["dt_next_ns"] = df["dt_next_ns"].astype(np.int64)
    for c in RUN_COLUMNS:
        df.insert(RUN_COLUMNS.index(c), c, meta[c])
    df.insert(0, "run_id", run_dir.name)
    df.to_parquet(out / f"{run_dir.name}.parquet", index=False)

    lab = df["label_raw"].to_numpy()
    return {
        "run_id": run_dir.name, **{c: meta[c] for c in RUN_COLUMNS}, "status": "ok",
        "rows": len(df), "flows": int(df["flow_num"].nunique()),
        "share_up": float((lab > 0).mean()) if len(lab) else 0.0,
        "share_down": float((lab < 0).mean()) if len(lab) else 0.0,
        "share_keep": float((lab == 0).mean()) if len(lab) else 0.0,
        "label_mean": float(lab.mean()) if len(lab) else 0.0,
    }


def run(module: Module, args: argparse.Namespace) -> None:
    sweep = args.sweep.resolve()
    if not sweep.is_dir():
        sys.exit(f"no sweep output in {sweep} (run ccml sweep first)")
    runs = sorted(d for d in sweep.iterdir()
                  if (d / "packets.parquet").is_file() and args.filter in d.name
                  and json.loads((d / "summary.json").read_text()).get("status") == "ok")
    if args.limit:
        runs = runs[: args.limit]
    out = dataset_dir(module.features, sweep.name)
    replay = compile_replay(module, args.coyote, out_dir("datasets", module.features, ".build"))
    print(f"feature set {module.features}: {len(runs)} runs of {sweep} -> {out}", flush=True)

    rows: list[dict[str, Any]] = []
    jobs = args.jobs or os.cpu_count() or 1
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(build_run, d, replay, out) for d in runs]
        for i, fut in enumerate(as_completed(futures), 1):
            m = fut.result()
            rows.append(m)
            print(f"[{i}/{len(runs)}] {m['run_id']}: {m['status']}, {m.get('rows', 0)} rows", flush=True)

    rows.sort(key=lambda m: m["run_id"])
    keys: list[str] = []
    for m in rows:
        keys += [k for k in m if k not in keys]
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / "dataset.json").write_text(json.dumps({
        "feature_set": module.features,
        "sweep": str(sweep),
        "features": replay.features,
        "aux": AUX,
        "feature_format": "ap_fixed<16,1> (value * 2^15 = int16)",
        "inference_interval_cycles": replay.info["inference_interval_cycles"],
        "label": "label_raw = log2(expert rate at the next inference point / expert rate now), clipped to the "
                 "module's action range by training",
        "run_columns": RUN_COLUMNS,
    }, indent=2) + "\n")
    bad = [m for m in rows if m["status"] != "ok"]
    print(f"{sum(m.get('rows', 0) for m in rows)} rows from {len(rows)} runs, {len(bad)} failed -> {out}")
    if bad:
        sys.exit(1)
