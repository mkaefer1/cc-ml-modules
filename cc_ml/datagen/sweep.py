"""ccml sweep: run a parameter sweep of the ns-3 rdma_cc scenarios and store each run's logs as Parquet.

    ccml sweep sweeps/dcqcn_base.toml
    ccml sweep sweeps/dcqcn_base.toml --limit 4 --jobs 4    # try a few runs
    ccml sweep sweeps/dcqcn_base.toml --filter many_to_one --dry-run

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

from cc_ml.paths import REPO


# ------------------------------------------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------------------------------------------
# First columns of a scenario's per-packet log: identifies the packet CSV among its outputs.
PACKET_HEADER = "time_ns,sender_id,receiver_id,flow_num,event"

# Column names of the queue log, for scenarios that write it without a header.
QUEUE_COLUMNS = ["time_ns", "switch_id", "port_id", "queue_occupancy"]


# ------------------------------------------------------------------------------------------------------------------
# ccml sweep
# ------------------------------------------------------------------------------------------------------------------
def run(args: argparse.Namespace) -> None:
    """ccml sweep <sweep file>: runs every combination of a sweep file's options as one ns-3 simulation.

    The sweep file names the ns-3 tree (ns3_dir), the output folder (out_dir, default out/ns3) and the sweep's name,
    the options common to all runs ([fixed]) and those to combine ([matrix], see expand_matrix). Steps:
      1. expand the matrix into runs; --filter keeps the runs whose id contains a text, --limit the first N;
         --dry-run only lists them;
      2. build the scenarios the runs need (unless --no-build) and check their binaries exist;
      3. skip the runs that already finished with status "ok" (unless --force), run the others in parallel
         (--jobs, else the sweep file's jobs, else the CPU count), each with execute;
      4. write manifest.csv: one line per run with its options, status and summary numbers, covering every run in
         the output folder, not only this call's selection.

    Args:
        args: the parsed command line of ccml sweep (sweep, jobs, filter, limit, force, no_build, dry_run).

    Raises:
        SystemExit: if the build fails or a binary is missing; with exit code 1 if any run of the manifest is not
            "ok".
    """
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


# ------------------------------------------------------------------------------------------------------------------
# Sweep definition
# ------------------------------------------------------------------------------------------------------------------
def expand_matrix(matrix: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """All combinations of a sweep's [matrix]: the Cartesian product of its lists.

    A plain list contributes one option per run (e.g. linkDelay = ["2us", "10us"]). A list of tables contributes
    several options that only make sense together (e.g. ecn = [{kmin = 50, kmax = 250, pmax = 0.5}, ...]): the table's
    keys become options of the run, and the list's own name disappears.

    Args:
        matrix: the [matrix] table, option name -> list of values.

    Returns:
        One dict of options per run, in product order (the first list varies slowest).
    """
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
    """The folder name of a run: the scenario, then option-value pairs in the order of the matrix, joined with "__".

    Characters other than letters, digits, ".", "_" and "-" become "_", e.g.
    rdma_many_to_one__linkDelay-2us__kmin-50__kmax-250__pmax-0.5__run-1.

    Args:
        opts: the run's options (from expand_matrix); must contain "scenario".

    Returns:
        The id.
    """
    parts = [str(opts["scenario"])]
    parts += [f"{k}-{v}" for k, v in opts.items() if k != "scenario"]
    return re.sub(r"[^A-Za-z0-9._-]", "_", "__".join(parts))


# ------------------------------------------------------------------------------------------------------------------
# One run
# ------------------------------------------------------------------------------------------------------------------
def execute(opts: dict[str, Any], fixed: dict[str, Any], binary: Path, run_dir: Path) -> dict[str, Any]:
    """Runs one simulation and converts its output.

    The run folder is emptied first. The scenario writes into run_dir/raw/ and is started there, since some scenarios
    also write files relative to the working directory. The command line and the simulator's output go to sim.log.
    After a successful run the logs are converted (convert_outputs) and raw/ is deleted; after a failure raw/ stays
    for inspection. A conversion error does not stop the sweep: the run is marked.

    Args:
        opts: the run's options; "scenario" selects the binary, the others become --key=value options.
        fixed: the sweep's [fixed] options (opts win on a conflict).
        binary: the scenario's executable.
        run_dir: the run's folder.

    Returns:
        The summary, also written to summary.json: run_id, the options, wall_s and status ("ok", "failed (exit N)",
        "no packet log" or "conversion failed: ..."), plus convert_outputs' numbers.
    """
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


def convert_outputs(raw: Path, run_dir: Path) -> dict[str, Any]:
    """Converts a scenario's CSV logs into Parquet files in the run folder, and computes summary numbers.

    The logs are recognized by name or header:
        packet log (header PACKET_HEADER)  -> packets.parquet; numbers: data_tx, acks, ecn_share (share of ACKs with
                                              ECN echo), flows, min_rtt_ns
        queue*.csv                         -> queue.parquet; number: max_queue_bytes
        dcqcn*.csv                         -> dcqcn_state.parquet
        params.json, fct*                  moved (fct as fct.txt)
    Any other file is moved unchanged.

    Args:
        raw: the folder the scenario wrote into.
        run_dir: the run's folder.

    Returns:
        The summary numbers; without "acks" if there was no packet log.

    Raises:
        Exception: whatever pandas raises on a malformed log (execute catches it).
    """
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


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def build(ns3_dir: Path, scenarios: list[str]) -> None:
    # ns-3.39's ./ns3 wrapper needs Python <= 3.13: run it with this project's interpreter
    """Builds the scenarios with ns-3's ./ns3 script, run by this project's interpreter (ns-3.39 needs Python 3.13 or
    older).

    Args:
        ns3_dir: the ns-3 tree.
        scenarios: the ns-3 targets.

    Raises:
        SystemExit: if the build fails.
    """
    cmd = [sys.executable, "./ns3", "build", *scenarios]
    print("building:", " ".join(scenarios), flush=True)
    if subprocess.run(cmd, cwd=ns3_dir).returncode != 0:
        sys.exit("ns-3 build failed")


def write_manifest(path: Path, summaries: list[dict[str, Any]]) -> None:
    """Writes run summaries as CSV; the columns are every key of any summary, in order of first appearance.

    Args:
        path: manifest.csv.
        summaries: one dict per run.
    """
    keys: list[str] = []
    for s in summaries:
        keys += [k for k in s if k not in keys]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summaries)


def cli_value(value: Any) -> str:
    """An option value as ns-3's command line expects it: booleans as true/false, everything else as str()."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def first_line(path: Path) -> str:
    """The first line of a text file, without surrounding whitespace (a CSV file's header)."""
    with open(path) as fh:
        return fh.readline().strip()
