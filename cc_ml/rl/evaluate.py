"""ccml rl-eval <module>: controllers on the evaluation cases of rl.toml [[eval.cases]] (rdma_rl_link) and
[[eval.scenarios]] (rdma_cc scenarios, by default the held-out ones), deterministic.

Controllers (--cc, comma-separated):
    dcqcn              ns-3's DCQCN with Coyote's parameters (the expert)
    network            the module's own network (firmware/, bit-exact with the FPGA)
    policy             the float policy of a run (out/<module>/rl/<run>/policy.mlp, or --policy FILE), its mean
    qat                the quantized actor of the run's fine-tuning (out/<module>/rl/<run>/qat/policy.mlp)
    module:<name>      another module's network, e.g. module:ml_general

The metrics come from the scenario's samples.csv (every 4.1 us), the same for every controller, measured after
the first --warmup-us:
    utilization        delivered bytes / what the bottleneck could deliver (follows capacity changes)
    queue_delay_us     bottleneck queue / bottleneck rate, mean and 99th percentile
    rtt_us             mean of the senders' last RTT samples
    jain               Jain's fairness index of the senders' throughputs (several senders)

For [[eval.scenarios]] the metrics come from the scenario's FCT and queue logs (every flow, every switch port):
    fct_slowdown_*     flow completion time / the flow's ideal FCT alone on the network: p50, p99, mean
    goodput_gbps       bytes of the finished flows / time from the first start to the last completion
    queue_*_kb         largest switch queue at each sample (every 0.5 us): mean, p99, max
    flows              finished flows (the logs know no others); unfinished_vs_best: fewer than the controller
                       that finished the most. Slowdowns and goodput cover finished flows only, so compare them
                       only between controllers that finished the same flows

    out/<module>/rl_eval/<name>/results.csv, scenarios.csv, plots/<case>.png (sending rate and queue over time)
"""
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from cc_ml.module import Module, load
from cc_ml.rl import config as rl_config
from cc_ml.rl import env as rl_env


# ------------------------------------------------------------------------------------------------------------------
# ccml rl-eval
# ------------------------------------------------------------------------------------------------------------------
def run(module: Module, args: Any) -> None:
    """ccml rl-eval <module>: runs controllers on the evaluation cases and prints and saves their metrics.

    Every controller of --cc (see controllers) runs every case of [[eval.cases]] (single links) and
    [[eval.scenarios]] (rdma_cc scenarios) once, deterministically; --case filters the cases by name, --only
    restricts to one of the two kinds. Results go to out/<module>/rl_eval/<name>/ (--name, default "latest"):
    results.csv and plots/<case>.png for the single-link cases, scenarios.csv for the scenarios; the simulation
    folders are deleted unless --keep-runs.

    Args:
        module: the module (its rl.toml, network and runs).
        args: the parsed command line of ccml rl-eval (config, set, cc, policy, run, case, only, name, warmup_us,
            jobs, keep_runs, no_build).

    Raises:
        SystemExit: if rl.toml has no evaluation cases, or a controller cannot be set up.
    """
    cfg = rl_config.override(rl_config.load(module, args.config), args.set)
    if not cfg["eval"]["cases"] and not cfg["eval"]["scenarios"]:
        raise SystemExit(f"{cfg['_path']}: no [[eval.cases]] or [[eval.scenarios]]")
    ctrls = controllers(module, args.cc, args.policy, args.run or "main")
    if not args.no_build:
        rl_env.build(scenarios=rl_env.scenarios_of(cfg))
    folder = module.out / "rl_eval" / (args.name or "latest")
    folder.mkdir(parents=True, exist_ok=True)
    what = getattr(args, "only", "") or ""
    res = [] if what == "scenarios" else run_cases(module, cfg, ctrls, folder / "runs", args.jobs, keep=True,
                                                    case_filter=args.case, warmup_us=args.warmup_us)
    sres = [] if what == "cases" else run_scenarios(cfg, ctrls, folder / "scen_runs", args.jobs,
                                                     keep=args.keep_runs, case_filter=args.case)
    if sres:
        _write_csv(folder / "scenarios.csv", sres)
    if not res:
        _print_scenarios(sres, folder)
        return
    _write_csv(folder / "results.csv", res)
    # the plots are in runs/plots; move them next to the results
    (folder / "runs" / "plots").replace(folder / "plots") if (folder / "runs" / "plots").exists() else None
    if not args.keep_runs:
        import shutil
        shutil.rmtree(folder / "runs", ignore_errors=True)
    print(f"{'case':24s} {'controller':20s} {'util':>6s} {'Gb/s':>7s} {'qdelay':>8s} {'q p99':>8s} "
          f"{'rtt':>7s} {'jain':>5s}")
    for r in res:
        if r["status"] != "ok":
            print(f"{r['case']:24s} {r['controller']:20s} {r['status']}")
            continue
        print(f"{r['case']:24s} {r['controller']:20s} {r['utilization']:6.3f} {r['throughput_gbps']:7.2f} "
              f"{r['queue_delay_us']:6.2f}us {r['queue_delay_p99_us']:6.2f}us {r['rtt_us']:5.1f}us "
              f"{r['jain']:5.2f}")
    print(f"\n{folder / 'results.csv'}, plots in {folder / 'plots'}")
    _print_scenarios(sres, folder)


# ------------------------------------------------------------------------------------------------------------------
# Controllers
# ------------------------------------------------------------------------------------------------------------------
def controllers(module: Module, spec: str, policy: Path | None, run: str) -> list[rl_env.Controller]:
    """The controllers named by --cc.

        dcqcn          ns-3's DCQCN with Coyote's parameters
        network        the module's converted network (firmware/), bit-exact with the FPGA
        policy         the float policy: --policy FILE, or out/<module>/rl/<run>/policy.mlp
        qat            the fine-tuned quantized actor: out/<module>/rl/<run>/qat/policy.mlp
        module:<name>  another module's network, e.g. module:ml_general

    Args:
        module: the evaluated module.
        spec: the comma-separated list of --cc.
        policy: --policy, a policy file for "policy".
        run: the run whose policy files are used.

    Returns:
        The controllers, in the order given.

    Raises:
        SystemExit: for an unknown name or a missing policy file.
    """
    out = []
    for item in [s.strip() for s in spec.split(",") if s.strip()]:
        if item == "dcqcn":
            out.append(rl_env.Controller("dcqcn"))
        elif item == "network":
            if not module.has_network:
                print(f"note: {module.name} has no network yet (firmware/): its 'network' keeps the rate (y = 0)")
            out.append(rl_env.Controller(f"{module.name}_network", module.name))
        elif item == "policy":
            p = policy or module.out / "rl" / run / "policy.mlp"
            if not p.is_file():
                raise SystemExit(f"{p} missing: train first (ccml rl {module.name}) or give --policy FILE")
            out.append(rl_env.Controller("policy", module.name, p.resolve()))
        elif item == "qat":
            p = module.out / "rl" / run / "qat" / "policy.mlp"
            if not p.is_file():
                raise SystemExit(f"{p} missing: fine-tune first (ccml rl-qat {module.name} --run {run})")
            out.append(rl_env.Controller("policy_qat", module.name, p.resolve()))
        elif item.startswith("module:"):
            other = load(item.split(":", 1)[1])
            out.append(rl_env.Controller(f"{other.name}_network", other.name))
        else:
            raise SystemExit(f"--cc {item}: expected dcqcn, network, policy or module:<name>")
    return out


# ------------------------------------------------------------------------------------------------------------------
# Single-link cases (rdma_rl_link, [[eval.cases]])
# ------------------------------------------------------------------------------------------------------------------
def run_cases(module: Module, cfg: dict[str, Any], ctrls: list[rl_env.Controller], folder: Path, jobs: int,
              keep: bool, case_filter: str = "", warmup_us: float = 500.0) -> list[dict[str, Any]]:
    """Runs every controller on the single-link evaluation cases and measures them.

    Each pair (case, controller) is one rdma_rl_link simulation with samples.csv on, in
    folder/<case>/<controller>/, in parallel. The metrics (see metrics) skip the first warmup_us.

    Args:
        module: the module (decision interval for the case durations).
        cfg: the configuration ([[eval.cases]], [env] for defaults).
        ctrls: the controllers.
        folder: where the simulations run.
        jobs: parallel simulations; 0 = number of CPU cores.
        keep: keep the folders and draw plots/<case>.png (rate and queue over time, all controllers);
            otherwise the folder is deleted.
        case_filter: only cases whose name contains this.
        warmup_us: start of the measured period (us).

    Returns:
        One row per (case, controller): case, controller, status and, if the run succeeded, the metrics and
        base_rtt_us.
    """
    cases = [c for c in cfg["eval"]["cases"] if case_filter in c["name"]]
    jobs = jobs or os.cpu_count() or 1
    tasks = []
    for c in cases:
        spec = rl_env.case_spec(module, c, cfg["env"])
        for ctrl in ctrls:
            tasks.append((c["name"], ctrl, spec, folder / c["name"] / ctrl.label))

    def one(task: tuple) -> dict[str, Any]:
        """Runs one (case, controller) simulation and measures it."""
        name, ctrl, spec, out = task
        info = rl_env.run_episode(spec, ctrl, out, log=False, samples=True)
        res: dict[str, Any] = {"case": name, "controller": ctrl.label, "status": info["status"]}
        if info["status"] == "ok":
            res.update(metrics(out, warmup_us * 1000))
            res["base_rtt_us"] = info["base_rtt_ns"] / 1000
        return res

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(one, tasks))
    if keep:
        for c in cases:
            plot_case(c["name"], {ctrl.label: folder / c["name"] / ctrl.label for ctrl in ctrls},
                      folder / "plots" / f"{c['name']}.png")
    else:
        import shutil
        shutil.rmtree(folder, ignore_errors=True)
    return results


def metrics(folder: Path, warmup_ns: float) -> dict[str, float]:
    """The metrics of a single-link simulation, from its samples.csv after the warm-up.

    samples.csv has one row per sender and sample time (every 4096 ns): acked bytes so far, sending rate, last RTT,
    bottleneck queue and rate. The senders' cumulative acked bytes are put on a common time grid; then
        utilization         delivered bytes / what the bottleneck could deliver (follows capacity changes)
        throughput_gbps     delivered, all senders
        queue_delay_us      bottleneck queue / bottleneck rate: mean; queue_delay_p99_us: 99th percentile
        queue_max_kb        the largest queue
        rtt_us              mean of the RTT samples
        jain                Jain's fairness index of the senders' throughputs (senders with traffic only)
        senders             number of senders

    Args:
        folder: the simulation's folder.
        warmup_ns: start of the measured period (ns).

    Returns:
        The metrics; only utilization and queue_delay_us (NaN) if fewer than two samples follow the warm-up.
    """
    s = read_samples(folder / "samples.csv")
    times = np.unique(s["time_ns"])
    senders = np.unique(s["sender"]).astype(int)
    # cumulative acked bytes per sender on the common time grid (0 before the sender's QP exists)
    acked = np.zeros((len(senders), len(times)))
    for i, snd in enumerate(senders):
        m = s["sender"] == snd
        idx = np.searchsorted(times, s["time_ns"][m])
        acked[i, idx] = s["acked_bytes"][m]
        acked[i] = np.maximum.accumulate(acked[i])
    per_t = {k: np.zeros(len(times)) for k in ("queue", "bott", "rate", "rtt", "nrtt")}
    idx = np.searchsorted(times, s["time_ns"])
    np.maximum.at(per_t["queue"], idx, s["queue_bytes"])
    np.maximum.at(per_t["bott"], idx, s["bottleneck_bps"])
    np.add.at(per_t["rate"], idx, s["rate_bps"])
    ok = s["rtt_ns"] > 0
    np.add.at(per_t["rtt"], idx[ok], s["rtt_ns"][ok])
    np.add.at(per_t["nrtt"], idx[ok], 1)
    w = times >= warmup_ns
    if w.sum() < 2:
        return {"utilization": float("nan"), "queue_delay_us": float("nan")}
    t = times[w]
    dt = np.diff(t)
    delivered = np.diff(acked[:, w].sum(axis=0))
    possible = per_t["bott"][w][1:] * dt * 1e-9 / 8
    qd = per_t["queue"][w] * 8 / per_t["bott"][w] * 1e6       # us
    rtt = per_t["rtt"][w] / np.maximum(per_t["nrtt"][w], 1)
    thr = (acked[:, w][:, -1] - acked[:, w][:, 0]) * 8 / (t[-1] - t[0])   # Gb/s per sender
    active = thr > 0
    jain = float(thr[active].sum() ** 2 / (active.sum() * (thr[active] ** 2).sum())) if active.any() else float("nan")
    return {
        "utilization": float(delivered.sum() / possible.sum()),
        "throughput_gbps": float(delivered.sum() * 8 / (t[-1] - t[0])),
        "queue_delay_us": float(qd.mean()),
        "queue_delay_p99_us": float(np.percentile(qd, 99)),
        "queue_max_kb": float(per_t["queue"][w].max() / 1e3),
        "rtt_us": float(rtt[per_t["nrtt"][w] > 0].mean() / 1000) if (per_t["nrtt"][w] > 0).any() else float("nan"),
        "jain": jain,
        "senders": int(len(senders)),
    }


def plot_case(case: str, runs: dict[str, Path], out: Path) -> None:
    """Draws one case for all controllers: the sum of the sending rates (with the bottleneck rate dashed) and the
    bottleneck queue over time.

    Args:
        case: the case's name (the title).
        runs: controller label -> its simulation folder (with samples.csv; missing ones are skipped).
        out: the PNG file.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    bottleneck = None
    for label, folder in runs.items():
        f = folder / "samples.csv"
        if not f.is_file():
            continue
        s = read_samples(f)
        times = np.unique(s["time_ns"])
        idx = np.searchsorted(times, s["time_ns"])
        rate, q, b = np.zeros(len(times)), np.zeros(len(times)), np.zeros(len(times))
        np.add.at(rate, idx, s["rate_bps"])
        np.maximum.at(q, idx, s["queue_bytes"])
        np.maximum.at(b, idx, s["bottleneck_bps"])
        line, = a1.plot(times / 1e6, rate / 1e9, lw=1, label=label)
        a2.plot(times / 1e6, q / 1e3, lw=1, color=line.get_color())
        bottleneck = (times, b)
    if bottleneck is not None:
        a1.plot(bottleneck[0] / 1e6, bottleneck[1] / 1e9, "k--", lw=0.8, label="bottleneck")
    a1.set_ylabel("sum of sending rates (Gb/s)")
    a2.set_ylabel("bottleneck queue (KB)")
    a2.set_xlabel("time (ms)")
    a1.legend(fontsize=8)
    a1.set_title(case)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------------
# Scenarios (rdma_cc, [[eval.scenarios]])
# ------------------------------------------------------------------------------------------------------------------
def run_scenarios(cfg: dict[str, Any], ctrls: list[rl_env.Controller], folder: Path, jobs: int, keep: bool,
                  case_filter: str = "") -> list[dict[str, Any]]:
    """Runs every controller on the scenario evaluation cases and measures them.

    Each pair (case, controller) is one rdma_cc scenario run with its logs on, in folder/<case>/<controller>/, in
    parallel. A row is marked held_out if its scenario or link delay is held out from training. Since the logs list
    finished flows only, unfinished_vs_best counts how many fewer flows a controller finished than the best one in
    the same case.

    Args:
        cfg: the configuration ([[eval.scenarios]], [scenarios]).
        ctrls: the controllers.
        folder: where the simulations run.
        jobs: parallel simulations; 0 = number of CPU cores.
        keep: keep the simulation folders.
        case_filter: only cases whose name contains this.

    Returns:
        One row per (case, controller): kind "scenario", case, scenario, held_out, controller, status, the metrics
        (see scenario_metrics) and unfinished_vs_best.
    """
    cases = [c for c in cfg["eval"].get("scenarios", []) if case_filter in c["name"]]
    jobs = jobs or os.cpu_count() or 1
    tasks = [(c, ctrl, folder / c["name"] / ctrl.label) for c in cases for ctrl in ctrls]

    def one(task: tuple) -> dict[str, Any]:
        """Runs one (case, controller) scenario and measures it."""
        case, ctrl, out = task
        spec = rl_env.scenario_case_spec(case)
        info = rl_env.run_episode(spec, ctrl, out, log=False)
        res: dict[str, Any] = {"kind": "scenario", "case": case["name"], "scenario": case["scenario"],
                               "held_out": int(case["scenario"] in cfg["scenarios"]["held_out"]
                                               or float(case.get("link_delay_us", 2.0))
                                               in map(float, cfg["scenarios"]["held_out_link_delays_us"])),
                               "controller": ctrl.label, "status": info["status"]}
        if info["status"] == "ok":
            res.update(scenario_metrics(out))
        if not keep:
            import shutil
            shutil.rmtree(out, ignore_errors=True)
        return res

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(one, tasks))
    # the logs list finished flows only: count what a controller left unfinished against the best controller
    for c in cases:
        same = [r for r in rows if r["case"] == c["name"]]
        most = max((int(r.get("flows", 0)) for r in same), default=0)
        for r in same:
            r["unfinished_vs_best"] = most - int(r.get("flows", 0))
    return rows


def scenario_metrics(folder: Path) -> dict[str, float]:
    """The metrics of an rdma_cc scenario run, from its FCT log and queue log.

        flows               flows in the FCT log, i.e. finished flows
        fct_slowdown_p50, _p99, _mean
                            flow completion time / the flow's ideal FCT alone on the network
        goodput_gbps        bytes of the finished flows / time from the first start to the last completion
        queue_mean_kb, queue_p99_kb, queue_max_kb
                            the largest switch queue at each sample time (every 0.5 us), over all ports

    Slowdowns and goodput cover finished flows only.

    Args:
        folder: the run's folder (fct*.txt, queue*.csv).

    Returns:
        The metrics; only flows (0) if there is no FCT log; no queue metrics without a queue log.
    """
    import pandas as pd
    fct_files = sorted(folder.glob("fct*.txt"))
    if not fct_files:
        return {"flows": 0}
    f = np.loadtxt(fct_files[0], usecols=(4, 5, 6, 7), ndmin=2)     # size, start ns, fct ns, ideal fct ns
    res: dict[str, float] = {"flows": int(len(f))}
    if len(f):
        slow = f[:, 2] / np.maximum(f[:, 3], 1)
        span = (f[:, 1] + f[:, 2]).max() - f[:, 1].min()
        res.update({"fct_slowdown_p50": float(np.percentile(slow, 50)),
                    "fct_slowdown_p99": float(np.percentile(slow, 99)), "fct_slowdown_mean": float(slow.mean()),
                    "goodput_gbps": float(f[:, 0].sum() * 8 / max(span, 1))})
    q_files = sorted(folder.glob("queue*.csv"))
    if q_files:
        q = pd.read_csv(q_files[0], usecols=["time_ns", "queue_occupancy"], engine="c")
        qmax = q.groupby("time_ns")["queue_occupancy"].max().to_numpy(dtype=np.float64) / 1e3
        if len(qmax):
            res.update({"queue_mean_kb": float(qmax.mean()), "queue_p99_kb": float(np.percentile(qmax, 99)),
                        "queue_max_kb": float(qmax.max())})
    return res


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def read_samples(path: Path) -> dict[str, np.ndarray]:
    """Reads rdma_rl_link's samples.csv into one float64 array per column."""
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)
    return {k: np.atleast_1d(data[k]).astype(np.float64) for k in data.dtype.names}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Writes result rows to a CSV file; the columns are every key of any row, in order of first appearance."""
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _print_scenarios(rows: list[dict[str, Any]], folder: Path) -> None:
    """Prints the scenario results as a table (held-out cases marked), followed by the path of scenarios.csv."""
    if not rows:
        return
    print(f"\n{'scenario':30s} {'controller':20s} {'slow p50':>8s} {'p99':>7s} {'Gb/s':>7s} {'q mean':>8s} "
          f"{'q p99':>8s} {'flows':>5s} {'unfin.':>6s}")
    for r in rows:
        name = r["case"] + (" (held out)" if r["held_out"] else "")
        if r["status"] != "ok" or "fct_slowdown_p50" not in r:
            print(f"{name:30s} {r['controller']:20s} {r['status']} {r.get('flows', '')} flows")
            continue
        print(f"{name:30s} {r['controller']:20s} {r['fct_slowdown_p50']:8.2f} {r['fct_slowdown_p99']:7.2f} "
              f"{r['goodput_gbps']:7.1f} {r.get('queue_mean_kb', float('nan')):6.1f}KB "
              f"{r.get('queue_p99_kb', float('nan')):6.1f}KB {r['flows']:5d} {r['unfinished_vs_best']:6d}")
    print(f"\n{folder / 'scenarios.csv'}")
