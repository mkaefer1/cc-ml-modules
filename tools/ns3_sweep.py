"""Run a parameter sweep of the ns-3 rdma_cc scenarios and store each run's logs as Parquet.

    uv run python tools/ns3_sweep.py datagen/sweeps/dcqcn_base.toml
    uv run python tools/ns3_sweep.py datagen/sweeps/dcqcn_base.toml --limit 4 --jobs 4    # try a few runs
    uv run python tools/ns3_sweep.py datagen/sweeps/dcqcn_base.toml --filter many_to_one --dry-run

The sweep file (TOML) names the scenarios and the option values to combine; every combination is one run.
The script builds the scenarios once, runs the simulations in parallel and converts each run's output:

    <out_dir>/<name>/
      manifest.csv                   one line per run: options, status, summary numbers
      <run id>/
        params.json                  all options of the run (written by the scenario)
        packets.parquet              DATA_TX / ACK / NACK rows: the training data
        dcqcn_state.parquet          sampled DCQCN state (rate, target rate, alpha, stage)
        queue.parquet                switch queue occupancy over time
        fct.txt                      flow completion times
        sim.log                      simulator output
        summary.json                 status and summary numbers

Runs with a summary.json of status "ok" are skipped, so an interrupted sweep continues where it stopped
(--force reruns everything). See wiki/data-generation.md.
"""
import argparse
import csv
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from cc_ml_modules.paths import REPO

PACKET_HEADER = "time_ns,sender_id,receiver_id,flow_num,event"
QUEUE_COLUMNS = ["time_ns", "switch_id", "port_id", "queue_occupancy"]


# ------------------------------------------------------------------------------------------------------------------
# Sweep definition
# ------------------------------------------------------------------------------------------------------------------

def expand_matrix(matrix: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Cartesian product of the matrix lists. A list of tables (e.g. ecn) contributes several options at once."""
    keys = list(matrix)
    runs = []
    for values in itertools.product(*(matrix[k] for k in keys)):
        opts: dict[str, Any] = {}
        for key, value in zip(keys, values):
            if isinstance(value, dict):
                opts.update(value)
            else:
                opts[key] = value
        runs.append(opts)
    return runs


def run_id(opts: dict[str, Any]) -> str:
    """Folder name of a run: scenario, then the varied options in a fixed order."""
    parts = [str(opts["scenario"])]
    parts += [f"{k}-{v}" for k, v in opts.items() if k != "scenario"]
    return re.sub(r"[^A-Za-z0-9._-]", "_", "__".join(parts))


def cli_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


# ------------------------------------------------------------------------------------------------------------------
# One run
# ------------------------------------------------------------------------------------------------------------------

def first_line(path: Path) -> str:
    with open(path) as fh:
        return fh.readline().strip()


def convert_outputs(raw: Path, run_dir: Path) -> dict[str, Any]:
    """Converts the scenario's CSV logs in raw/ to Parquet in run_dir. Returns summary numbers."""
    summary: dict[str, Any] = {}
    for path in sorted(raw.iterdir()):
        name = path.name
        if name == "params.json":
            shutil.move(path, run_dir / name)
        elif name.startswith("fct"):
            shutil.move(path, run_dir / "fct.txt")
        elif path.suffix == ".csv":
            header = first_line(path)
            if header.startswith(PACKET_HEADER):
                df = pd.read_csv(path, skipinitialspace=True, dtype={"flow_num": "uint64", "event": "category"})
                df.to_parquet(run_dir / "packets.parquet", index=False)
                acks = df[df["event"] == "ACK"]
                summary["data_tx"] = int((df["event"] == "DATA_TX").sum())
                summary["acks"] = int(len(acks))
                summary["ecn_share"] = float(acks["ecn"].mean()) if len(acks) else 0.0
                summary["flows"] = int(df["flow_num"].nunique())
                summary["min_rtt_ns"] = int(acks["curr_rtt"].min()) if len(acks) else None
            elif name.startswith("queue"):
                has_header = not header.split(",")[0].isdigit()
                df = pd.read_csv(path, header=0 if has_header else None, names=None if has_header else QUEUE_COLUMNS)
                df.to_parquet(run_dir / "queue.parquet", index=False)
                summary["max_queue_bytes"] = int(df.iloc[:, 3].max()) if len(df) else 0
            elif name.startswith("dcqcn"):
                df = pd.read_csv(path, dtype={"flow_num": "uint64"} if "flow_num" in header else None)
                df.to_parquet(run_dir / "dcqcn_state.parquet", index=False)
            else:
                shutil.move(path, run_dir / name)  # unknown log: keep as it is
        else:
            shutil.move(path, run_dir / name)
    return summary


def execute(opts: dict[str, Any], fixed: dict[str, Any], binary: Path, run_dir: Path) -> dict[str, Any]:
    """Runs one simulation and converts its output. Returns the run's summary (also written to summary.json)."""
    if run_dir.exists():
        shutil.rmtree(run_dir)
    raw = run_dir / "raw"
    raw.mkdir(parents=True)

    args = [str(binary), f"--outDir={raw}"]
    args += [f"--{k}={cli_value(v)}" for k, v in {**fixed, **opts}.items() if k != "scenario"]
    start = time.time()
    with open(run_dir / "sim.log", "w") as log:
        log.write(" ".join(args) + "\n\n")
        log.flush()
        # The scenarios write a few files relative to the working directory (e.g. data_out/): keep them in raw/
        proc = subprocess.run(args, cwd=raw, stdout=log, stderr=subprocess.STDOUT)
    summary: dict[str, Any] = {"run_id": run_dir.name, **opts, "wall_s": round(time.time() - start, 1)}

    if proc.returncode != 0:
        summary["status"] = f"failed (exit {proc.returncode})"
    else:
        try:
            summary.update(convert_outputs(raw, run_dir))
            summary["status"] = "ok" if "acks" in summary else "no packet log"
        except Exception as e:  # keep the sweep going; the run is marked and can be inspected
            summary["status"] = f"conversion failed: {e}"
    if summary["status"] == "ok":
        shutil.rmtree(raw, ignore_errors=True)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# ------------------------------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------------------------------

def build(ns3_dir: Path, scenarios: list[str]) -> None:
    # ns-3.39's ./ns3 wrapper needs Python <= 3.13: run it with this project's interpreter
    cmd = [sys.executable, "./ns3", "build", *scenarios]
    print("building:", " ".join(scenarios), flush=True)
    if subprocess.run(cmd, cwd=ns3_dir).returncode != 0:
        sys.exit("ns-3 build failed")


def write_manifest(path: Path, summaries: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for s in summaries:
        keys += [k for k in s if k not in keys]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summaries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep", type=Path, help="sweep file (TOML), e.g. datagen/sweeps/dcqcn_base.toml")
    parser.add_argument("--jobs", type=int, help="parallel simulations (default: from the sweep file)")
    parser.add_argument("--filter", default="", help="only runs whose id contains this text")
    parser.add_argument("--limit", type=int, help="only the first N runs (after --filter)")
    parser.add_argument("--force", action="store_true", help="rerun runs that already finished")
    parser.add_argument("--no-build", action="store_true", help="skip building the scenarios")
    parser.add_argument("--dry-run", action="store_true", help="list the runs and exit")
    args = parser.parse_args()

    cfg = tomllib.loads(args.sweep.read_text())
    ns3_dir = (REPO / cfg["ns3_dir"]).resolve()
    out = (REPO / cfg.get("out_dir", "out/ns3") / cfg["name"]).resolve()
    jobs = args.jobs or cfg.get("jobs") or os.cpu_count() or 1
    fixed: dict[str, Any] = cfg.get("fixed", {})

    runs = [o for o in expand_matrix(cfg["matrix"]) if args.filter in run_id(o)]
    if args.limit:
        runs = runs[: args.limit]
    print(f"sweep {cfg['name']}: {len(runs)} runs, {jobs} in parallel -> {out}")
    if args.dry_run:
        for o in runs:
            print(" ", run_id(o))
        return

    scenarios = sorted({str(o["scenario"]) for o in runs})
    if not args.no_build:
        build(ns3_dir, scenarios)
    binaries = {s: ns3_dir / "build" / "examples" / "rdma_cc" / f"ns3.39-{s}-optimized" for s in scenarios}
    for scenario, binary in binaries.items():
        if not binary.is_file():
            sys.exit(f"missing binary for {scenario}: {binary}")

    out.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    todo = []
    for o in runs:
        run_dir = out / run_id(o)
        done = run_dir / "summary.json"
        if not args.force and done.is_file() and json.loads(done.read_text()).get("status") == "ok":
            summaries.append(json.loads(done.read_text()))
        else:
            todo.append((o, run_dir))
    print(f"{len(summaries)} already done, {len(todo)} to run", flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(execute, o, fixed, binaries[str(o["scenario"])], d): d for o, d in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            s = fut.result()
            summaries.append(s)
            print(f"[{i}/{len(todo)}] {s['run_id']}: {s['status']} ({s['wall_s']} s)", flush=True)

    # The manifest covers every run of the sweep file seen so far, not only this invocation's selection
    for d in sorted(out.iterdir()):
        f = d / "summary.json"
        if f.is_file() and all(s["run_id"] != d.name for s in summaries):
            summaries.append(json.loads(f.read_text()))
    summaries.sort(key=lambda s: s["run_id"])
    write_manifest(out / "manifest.csv", summaries)
    failed = [s for s in summaries if s.get("status") != "ok"]
    print(f"manifest: {out / 'manifest.csv'} ({len(summaries)} runs, {len(failed)} not ok)")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
