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
import shutil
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
                                                     keep=args.keep_runs, case_filter=args.case,
                                                     plots=folder / "plots")
    if sres:
        _write_csv(folder / "scenarios.csv", sres)
    if not res:
        _print_scenarios(sres, folder)
        return
    _write_csv(folder / "results.csv", res)
    # the case plots are in runs/plots; move them next to the results (plots/ also holds the scenario plots)
    if (folder / "runs" / "plots").is_dir():
        (folder / "plots").mkdir(exist_ok=True)
        for f in (folder / "runs" / "plots").iterdir():
            f.replace(folder / "plots" / f.name)
    if not args.keep_runs:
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
                  case_filter: str = "", plots: Path | None = None) -> list[dict[str, Any]]:
    """Runs every controller on the scenario evaluation cases, measures them and optionally plots them.

    Each pair (case, controller) is one rdma_cc scenario run with its logs on, in folder/<case>/<controller>/, in
    parallel. A row is marked held_out if its scenario or link delay is held out from training. Since the logs list
    finished flows only, unfinished_vs_best counts how many fewer flows a controller finished than the best one in
    the same case. With plots, every case gets two figures with all controllers (plot_scenario,
    plot_scenario_flows): plots/scenario_<case>.png and plots/scenario_<case>_flows.png.

    Args:
        cfg: the configuration ([[eval.scenarios]], [scenarios]).
        ctrls: the controllers.
        folder: where the simulations run.
        jobs: parallel simulations; 0 = number of CPU cores.
        keep: keep the simulation folders (without it the folder is deleted, after plotting if plots is set).
        case_filter: only cases whose name contains this.
        plots: folder for the plots; None: no plots (training's periodic evaluation).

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
        if not keep and plots is None:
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
    if plots is not None:
        for c in cases:
            runs = {r["controller"]: folder / c["name"] / r["controller"] for r in rows
                    if r["case"] == c["name"] and r["status"] == "ok"}
            held = any(r["held_out"] for r in rows if r["case"] == c["name"])
            title = (f"{c['name']}: {c['scenario']}, link delay {float(c.get('link_delay_us', 2.0)):g} us"
                     + (" (held out)" if held else " (trained)"))
            if runs:
                logs = {label: read_scenario_logs(d) for label, d in runs.items()}
                plot_scenario(title, logs, plots / f"scenario_{c['name']}.png")
                plot_scenario_flows(title, logs, plots / f"scenario_{c['name']}_flows.png")
    if not keep:
        shutil.rmtree(folder, ignore_errors=True)
    return rows


def scenario_metrics(folder: Path) -> dict[str, float]:
    """The metrics of an rdma_cc scenario run, from its FCT log and queue log.

        flows               finished flows in the FCT log
        stopped_flows       flows the scenario stopped before they finished (rdma_dynamic at a phase change): the FCT
                            log lists them with size 0 and the time until the stop, so they are left out of the rest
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
    if not fct_files or not fct_files[0].stat().st_size:      # no flow finished
        return {"flows": 0}
    f = np.loadtxt(fct_files[0], usecols=(4, 5, 6, 7), ndmin=2)     # size, start ns, fct ns, ideal fct ns
    stopped = f[:, 0] == 0
    res: dict[str, float] = {"flows": int((~stopped).sum()), "stopped_flows": int(stopped.sum())}
    f = f[~stopped]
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


def plot_scenario(title: str, logs: dict[str, dict[str, Any]], out: Path, bins: int = 600) -> None:
    """Draws one scenario case for all controllers over time: what the network did.

    Five panels with a common time axis, one line per controller:
        sending rate     the sum of all QPs' sending rates (the controllers' decisions)
        acknowledged     bytes acknowledged per time, as the senders see it (goodput, headers included)
        queue            the largest switch queue (over all ports) in each time bin
        RTT              mean RTT of the ACKs in each time bin
        ECN              share of ACKs with an ECN echo in each time bin
    Time is cut into `bins` equal bins up to the last event of any controller, so all lines share the bins.

    Args:
        title: the figure's title (case, scenario, link delay, held out or trained).
        logs: controller label -> its logs (read_scenario_logs).
        out: the PNG file; its folder is created.
        bins: number of time bins.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    span = max([_last_time(lg) for lg in logs.values()] + [1.0])
    edges = np.linspace(0.0, span, bins + 1)
    mid_ms = (edges[:-1] + edges[1:]) / 2 / 1e6
    width_s = (edges[1] - edges[0]) / 1e9
    fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True)
    for i, (label, lg) in enumerate(logs.items()):
        color = f"C{i}"
        if "rate" in lg:
            tot = lg["rate"].groupby("time_ns")["rate_bps"].sum()
            axes[0].plot(mid_ms, _binned(tot.index.to_numpy(np.float64), tot.to_numpy(np.float64), edges, "mean0")
                         / 1e9, color=color, lw=1, label=label)
        if "ack_t" in lg:
            axes[1].plot(mid_ms, _binned(lg["ack_t"], lg["ack_bytes"], edges, "sum") * 8 / width_s / 1e9,
                         color=color, lw=1)
        if "q_t" in lg:
            axes[2].plot(mid_ms, _binned(lg["q_t"], lg["q"], edges, "max") / 1e3, color=color, lw=1)
        if "rtt_t" in lg:
            axes[3].plot(mid_ms, _binned(lg["rtt_t"], lg["rtt"], edges, "mean") / 1e3, color=color, lw=1)
        if "ack_t" in lg:
            axes[4].plot(mid_ms, _binned(lg["ack_t"], lg["ack_ecn"], edges, "mean"), color=color, lw=1)
    for ax, ylabel in zip(axes, ["sum of sending rates (Gb/s)", "acknowledged (Gb/s)", "largest switch queue (KB)",
                                 "mean RTT (us)", "ACKs with ECN echo"]):
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[4].set_ylim(-0.02, 1.02)
    axes[-1].set_xlabel("time (ms)")
    axes[0].legend(fontsize=8)
    axes[0].set_title(title)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_scenario_flows(title: str, logs: dict[str, dict[str, Any]], out: Path) -> None:
    """Draws one scenario case per flow, for all controllers: how fair and how fast the flows were.

    Top left: the distribution (CDF) of the flow completion slowdown (FCT / ideal FCT, log scale), one line per
    controller; the legend gives each controller's number of finished flows (unfinished and stopped flows are
    missing; stopped ones are counted in the legend).
    Top right: slowdown against flow size, one point per finished flow: shows whether short or long flows suffer.
    Bottom: one panel per controller with every QP's sending rate over time (one thin line per QP): oscillations,
    unfairness and starved flows are visible here.

    Args:
        title: the figure's title.
        logs: controller label -> its logs (read_scenario_logs).
        out: the PNG file; its folder is created.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = len(logs)
    fig = plt.figure(figsize=(max(10.0, 4.5 * k), 8.5))
    grid = fig.add_gridspec(2, 2 * k)
    cdf, scatter = fig.add_subplot(grid[0, :k]), fig.add_subplot(grid[0, k:])
    rate_axes = [fig.add_subplot(grid[1, 2 * i:2 * i + 2]) for i in range(k)]
    for i, (label, lg) in enumerate(logs.items()):
        color = f"C{i}"
        f = lg["fct"]
        if len(f):
            slow = np.sort(f[:, 2] / np.maximum(f[:, 3], 1))
            stopped = f", {lg['stopped']} stopped" if lg["stopped"] else ""
            cdf.step(slow, np.arange(1, len(slow) + 1) / len(slow), where="post", color=color, lw=1.2,
                     label=f"{label} ({len(slow)} flows{stopped})")
            scatter.scatter(f[:, 0], f[:, 2] / np.maximum(f[:, 3], 1), s=10, alpha=0.6, color=color, label=label)
        else:
            cdf.plot([], [], color=color, label=f"{label} (0 flows)")
        ax = rate_axes[i]
        if "rate" in lg:
            for _, g in lg["rate"].groupby("qp"):
                ax.plot(g["time_ns"].to_numpy() / 1e6, g["rate_bps"].to_numpy() / 1e9, lw=0.6, alpha=0.7)
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("time (ms)")
        ax.grid(alpha=0.3)
    rate_axes[0].set_ylabel("sending rate per QP (Gb/s)")
    slows = [lg["fct"][:, 2] / np.maximum(lg["fct"][:, 3], 1) for lg in logs.values() if len(lg["fct"])]
    sizes = [lg["fct"][:, 0] for lg in logs.values() if len(lg["fct"])]
    _log_if_wide(cdf, "x", slows)
    cdf.set_xlabel("flow completion slowdown (FCT / ideal FCT)")
    cdf.set_ylabel("share of finished flows")
    cdf.legend(fontsize=8)
    cdf.grid(alpha=0.3)
    _log_if_wide(scatter, "x", sizes)
    _log_if_wide(scatter, "y", slows)
    scatter.set_xlabel("flow size (bytes)")
    scatter.set_ylabel("slowdown")
    scatter.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def read_samples(path: Path) -> dict[str, np.ndarray]:
    """Reads rdma_rl_link's samples.csv into one float64 array per column."""
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)
    return {k: np.atleast_1d(data[k]).astype(np.float64) for k in data.dtype.names}


def read_scenario_logs(folder: Path) -> dict[str, Any]:
    """Reads what the scenario plots need from a scenario run's logs (written with --logs=true).

    Returns:
        fct: [flows, 4] size (bytes), start (ns), FCT (ns), ideal FCT (ns) of the finished flows (empty if none);
        stopped: number of flows the scenario stopped (size 0 in the FCT log; see scenario_metrics);
        rate: the DCQCN-state log's rows (time_ns, rate_bps, qp): every active QP's sending rate every 5 us,
            whatever the controller; qp numbers the QPs (sender, receiver and flow, as far as the log has them);
        ack_t, ack_ecn, ack_bytes: time, ECN echo (0/1) and acknowledged packet size of every ACK;
        rtt_t, rtt: time and RTT (ns) of every ACK with a valid RTT (ns-3 reports the absolute time when it lacks
            the send time);
        q_t, q: the largest queue (bytes) over all switch ports at every queue sample time (every 0.5 us).
        Keys of a missing log are left out.

    The scenarios name their logs differently, so the logs are recognized by their header: the packet log starts
    with time_ns,sender_id,receiver_id,flow_num,event (as in ccml sweep), the DCQCN-state log has target_rate_bps,
    the queue log has queue_occupancy. A scenario with a single QP (rdma_one2one) logs no sender and receiver.
    """
    import pandas as pd

    logs: dict[str, Any] = {"fct": np.zeros((0, 4)), "stopped": 0}
    fct = sorted(folder.glob("fct*.txt"))
    if fct and fct[0].stat().st_size:
        f = np.loadtxt(fct[0], usecols=(4, 5, 6, 7), ndmin=2)
        logs.update(fct=f[f[:, 0] > 0], stopped=int((f[:, 0] == 0).sum()))
    packets, rate, queue = [], [], []
    for f in sorted(folder.glob("*.csv")):
        with open(f) as fh:
            head = fh.readline()
        if head.startswith("time_ns,sender_id,receiver_id,flow_num,event"):
            packets.append(f)
        elif "target_rate_bps" in head:
            rate.append(f)
        elif "queue_occupancy" in head:
            queue.append(f)
    if rate:
        r = pd.read_csv(rate[0])
        keys = [k for k in ("sender_id", "receiver_id", "flow_num") if k in r.columns]
        r["qp"] = r.groupby(keys).ngroup() if keys else 0
        logs["rate"] = r[["time_ns", "rate_bps", "qp"]]
    if packets:
        # DATA_RX rows carry no size: the ACKs carry the size of the packet they acknowledge
        d = pd.read_csv(packets[0], usecols=["time_ns", "event", "ecn", "curr_rtt", "pkt_size"],
                        dtype={"event": "category"})
        ack = d[d["event"] == "ACK"]
        t, rtt = ack["time_ns"].to_numpy(np.float64), ack["curr_rtt"].to_numpy(np.float64)
        ok = (rtt > 0) & (rtt < t)
        logs.update(ack_t=t, ack_ecn=ack["ecn"].to_numpy(np.float64), ack_bytes=ack["pkt_size"].to_numpy(np.float64),
                    rtt_t=t[ok], rtt=rtt[ok])
    if queue:
        q = pd.read_csv(queue[0], usecols=["time_ns", "queue_occupancy"]).groupby("time_ns")["queue_occupancy"].max()
        logs.update(q_t=q.index.to_numpy(np.float64), q=q.to_numpy(np.float64))
    return logs


def _last_time(logs: dict[str, Any]) -> float:
    """The time (ns) of a scenario run's last ACK or rate sample: the end of its traffic (the queue log goes on until
    the simulation stops)."""
    ends = [float(logs["ack_t"].max())] if "ack_t" in logs and len(logs["ack_t"]) else []
    if "rate" in logs and len(logs["rate"]):
        ends.append(float(logs["rate"]["time_ns"].max()))
    if not ends and "q_t" in logs and len(logs["q_t"]):
        ends.append(float(logs["q_t"].max()))
    return max(ends, default=0.0)


def _log_if_wide(ax: Any, axis: str, values: list[np.ndarray]) -> None:
    """Puts an axis on a log scale if its positive values span more than a factor of 20; a narrower range stays
    linear (a log axis without a full decade gets unreadable tick labels)."""
    v = np.concatenate(values) if values else np.zeros(0)
    v = v[v > 0]
    if len(v) and v.max() / v.min() > 20:
        (ax.set_xscale if axis == "x" else ax.set_yscale)("log")


def _binned(t: np.ndarray, v: np.ndarray, edges: np.ndarray, how: str) -> np.ndarray:
    """Aggregates values into time bins: "sum", "max" (NaN in empty bins), "mean" (NaN in empty bins) or "mean0"
    (0 in empty bins: a rate where nothing was sending)."""
    n = len(edges) - 1
    i = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n - 1)
    if how == "sum":
        return np.bincount(i, v, n)
    if how == "max":
        out = np.full(n, np.nan)
        np.fmax.at(out, i, v)
        return out
    cnt, tot = np.bincount(i, minlength=n), np.bincount(i, v, n)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0 if how == "mean0" else np.nan)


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
    print(f"\n{folder / 'scenarios.csv'}, plots in {folder / 'plots'} (scenario_<case>.png, scenario_<case>_flows.png)")
