"""ccml rl-eval <module>: controllers on the evaluation cases of rl.toml [[eval.cases]], deterministic.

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

    out/<module>/rl_eval/<name>/results.csv, plots/<case>.png (sending rate and queue over time)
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


def read_samples(path: Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)
    return {k: np.atleast_1d(data[k]).astype(np.float64) for k in data.dtype.names}


def metrics(folder: Path, warmup_ns: float) -> dict[str, float]:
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


def run_cases(module: Module, cfg: dict[str, Any], ctrls: list[rl_env.Controller], folder: Path, jobs: int,
              keep: bool, case_filter: str = "", warmup_us: float = 500.0) -> list[dict[str, Any]]:
    cases = [c for c in cfg["eval"]["cases"] if case_filter in c["name"]]
    jobs = jobs or os.cpu_count() or 1
    tasks = []
    for c in cases:
        spec = rl_env.case_spec(module, c, cfg["env"])
        for ctrl in ctrls:
            tasks.append((c["name"], ctrl, spec, folder / c["name"] / ctrl.label))

    def one(task: tuple) -> dict[str, Any]:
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


def controllers(module: Module, spec: str, policy: Path | None, run: str) -> list[rl_env.Controller]:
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


def run(module: Module, args: Any) -> None:
    cfg = rl_config.override(rl_config.load(module, args.config), args.set)
    if not cfg["eval"]["cases"]:
        raise SystemExit(f"{cfg['_path']}: no [[eval.cases]]")
    ctrls = controllers(module, args.cc, args.policy, args.run or "main")
    if not args.no_build:
        rl_env.build()
    folder = module.out / "rl_eval" / (args.name or "latest")
    res = run_cases(module, cfg, ctrls, folder / "runs", args.jobs, keep=True, case_filter=args.case,
                    warmup_us=args.warmup_us)
    keys: list[str] = []
    for r in res:
        keys += [k for k in r if k not in keys]
    with open(folder / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(res)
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
