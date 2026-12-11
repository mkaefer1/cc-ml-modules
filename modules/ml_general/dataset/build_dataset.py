"""Build the imitation-learning dataset of ml_general from an ns-3 sweep (DCQCN as the expert).

    uv run python modules/ml_general/dataset/build_dataset.py out/ns3/dcqcn_base --coyote ~/git/eth/Coyote
    uv run python modules/ml_general/dataset/build_dataset.py out/ns3/dcqcn_base --coyote ~/git/eth/Coyote --limit 5

For every run of the sweep, the sender-side events of each flow are replayed in time order through the module's
feature preprocessor (features/features.hpp, compiled with g++ into replay.cpp), which writes the feature vector
at every inference point (the first ACK at least 4096 cycles = 16.4 us after the previous point). The label of a
point is what the expert did over the following interval:

    label = log2(expert rate at the next inference point / expert rate at this point), clipped to [-1, 0.25]

Besides the features (model inputs), every row carries simulation metadata that only the training loss uses
(AUX columns, never a model input): the flow's seniority (share of its bytes acknowledged), the RTT ratio
(latest RTT / the run's base RTT), and the ECN echo of the current ACK and of the last 8 ACKs.

Output (out/ml_general/dataset/<sweep>/):
    <run id>.parquet   one row per inference point: run metadata, flow, time, rate, features, label, AUX
    manifest.csv       one line per run: rows, label statistics
    dataset.json       feature names, label definition, parameters (read by training)

See wiki/data-generation.md.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cc_ml_modules.hls_env import make_env
from cc_ml_modules.paths import out_dir

MODULE = "ml_general"
HERE = Path(__file__).resolve().parent

# Order and meaning as in features/features.hpp
FEATURES: list[str] = [
    "q_fast",         # log2(rtt_fast / base RTT) / 8
    "q_slow",         # log2(rtt_slow / base RTT) / 8
    "rtt_trend",      # log2(rtt_fast / rtt_slow) / 2
    "ecn_fast",       # per-ACK EWMA of the ECN echo
    "ecn_alpha",      # per-interval EWMA of "ECN seen", DCQCN-alpha-like
    "t_since_ecn",    # log2(cycles since the last ECN) / 32
    "t_since_infer",  # log2(cycles since the previous inference point) / 32
    "rate",           # log2(rate / line rate) / 16
]
# Simulation metadata for the training loss (not model inputs)
AUX: list[str] = [
    "seniority",      # bytes acknowledged / flow size, in [0, 1] (ACKs so far x payload)
    "rtt_ratio",      # latest valid RTT / the run's base RTT (smallest valid RTT of the run)
    "ecn_curr",       # ECN echo of the ACK at this inference point (0/1)
    "ecn_sum8",       # ECN echoes among the last 8 ACKs of the flow, this one included (0..8)
]
PAYLOAD_BYTES = 4096
ECN_WINDOW = 8
INFER_INTERVAL_CYCLES = 4096
LABEL_MIN, LABEL_MAX = -1.0, 0.25

KIND = {"DATA_TX": 0, "ACK": 1, "NACK": 2}
EVENT_DTYPE = np.dtype([("time_ns", "<i8"), ("flow", "<u8"), ("kind", "<i4"), ("ece", "<i4"),
                        ("rtt_ns", "<i8"), ("rate_bps", "<i8")])                    # struct ReplayEvent
POINT_DTYPE = np.dtype([("flow", "<u8"), ("time_ns", "<i8"), ("rate_bps", "<i8"),
                        ("x", "<i2", (len(FEATURES),))])                            # struct ReplayPoint
RUN_COLUMNS = ["scenario", "linkDelay", "kmin", "kmax", "pmax", "run"]


def compile_replay(coyote: Path, build: Path) -> Path:
    env = make_env(MODULE, coyote, build / "include")
    exe = build / "replay"
    cmd = ["g++", "-std=c++14", "-O2", "-Wall", "-Wno-unknown-pragmas", *env.gcc_flags(),
           str(HERE / "replay.cpp"), "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr)
        sys.exit("compiling replay.cpp failed")
    return exe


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


def build_run(run_dir: Path, replay: Path, out: Path) -> dict[str, Any]:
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

    events_bin = out / f"{run_dir.name}.events.bin"
    points_bin = out / f"{run_dir.name}.points.bin"
    ev.tofile(events_bin)
    r = subprocess.run([str(replay), str(events_bin), str(points_bin)], capture_output=True, text=True)
    events_bin.unlink()
    if r.returncode != 0:
        return {"run_id": run_dir.name, "status": f"replay failed: {r.stderr.strip()}"}
    pts = np.fromfile(points_bin, dtype=POINT_DTYPE)
    points_bin.unlink()

    df = pd.DataFrame({"flow_num": pts["flow"], "time_ns": pts["time_ns"], "rate_bps": pts["rate_bps"]})
    for k, name in enumerate(FEATURES):
        df[name] = (pts["x"][:, k] / 32768.0).astype(np.float32)
    # Label: what the expert did until the next inference point of the same flow
    grp = df.groupby("flow_num", sort=False)
    next_rate = grp["rate_bps"].shift(-1)
    df["dt_next_ns"] = grp["time_ns"].shift(-1) - df["time_ns"]
    df["label_raw"] = np.log2(next_rate / df["rate_bps"]).astype(np.float32)
    df = df[next_rate.notna() & (df["rate_bps"] > 0)].copy()   # the last point of a flow has no label
    add_loss_metadata(df, pk)
    df["label"] = df["label_raw"].clip(LABEL_MIN, LABEL_MAX).astype(np.float32)
    df["dt_next_ns"] = df["dt_next_ns"].astype(np.int64)
    for c in RUN_COLUMNS:
        df.insert(RUN_COLUMNS.index(c), c, meta[c])
    df.insert(0, "run_id", run_dir.name)
    df.to_parquet(out / f"{run_dir.name}.parquet", index=False)

    lab = df["label"].to_numpy()
    return {
        "run_id": run_dir.name, **{c: meta[c] for c in RUN_COLUMNS}, "status": "ok",
        "rows": len(df), "flows": int(df["flow_num"].nunique()),
        "share_up": float((lab > 0).mean()) if len(lab) else 0.0,
        "share_down": float((lab < 0).mean()) if len(lab) else 0.0,
        "share_keep": float((lab == 0).mean()) if len(lab) else 0.0,
        "label_mean": float(lab.mean()) if len(lab) else 0.0,
        "clipped": int((df["label_raw"] != df["label"]).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep", type=Path, help="sweep output folder, e.g. out/ns3/dcqcn_base")
    parser.add_argument("--coyote", type=Path, required=True, help="path to the Coyote checkout (CC interface)")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--filter", default="", help="only runs whose id contains this text")
    parser.add_argument("--limit", type=int, help="only the first N runs (after --filter)")
    args = parser.parse_args()

    sweep = args.sweep.resolve()
    runs = sorted(d for d in sweep.iterdir()
                  if (d / "packets.parquet").is_file() and args.filter in d.name
                  and json.loads((d / "summary.json").read_text()).get("status") == "ok")
    if args.limit:
        runs = runs[: args.limit]
    out = out_dir(MODULE) / "dataset" / sweep.name
    out.mkdir(parents=True, exist_ok=True)
    replay = compile_replay(args.coyote, out_dir(MODULE) / "dataset")
    print(f"{len(runs)} runs of {sweep} -> {out}", flush=True)

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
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
        "module": MODULE,
        "sweep": str(sweep),
        "features": FEATURES,
        "aux": AUX,
        "feature_format": "ap_fixed<16,1> (value * 2^15 = int16)",
        "inference_interval_cycles": INFER_INTERVAL_CYCLES,
        "label": "log2(expert rate at the next inference point / expert rate now)",
        "label_clip": [LABEL_MIN, LABEL_MAX],
        "run_columns": RUN_COLUMNS,
    }, indent=2) + "\n")
    bad = [m for m in rows if m["status"] != "ok"]
    print(f"{sum(m.get('rows', 0) for m in rows)} rows from {len(rows)} runs, {len(bad)} failed -> {out}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
