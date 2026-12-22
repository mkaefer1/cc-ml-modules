"""ccml rl-plots: plots of an RL run's training history (PNG files in <run>/plots/).

    ccml rl-plots rl_general --run bc_main          # -> out/rl_general/rl/bc_main/plots/
    ccml rl-plots rl_general --run bc_main --qat    # the fine-tuning: out/rl_general/rl/bc_main/qat/plots/

Reads what training writes: log.csv (one row per round) and eval.csv / eval_scenarios.csv (one row per case and
evaluation). It works on a finished run and on one that is still training; training itself redraws the plots
after every checkpoint and evaluation.

    training_reward.png   reward per decision and its terms (throughput, latency, ECN, loss), and the actions
    training_ppo.png      PPO's health: approximate KL, explained variance, sigma, clip fraction, losses, failed
                          episodes and time per round
    eval_cases.png        the periodic evaluation on [[eval.cases]]: utilization and queue delay per case
    eval_scenarios.png    the periodic evaluation on [[eval.scenarios]]: slowdowns, goodput, queue and finished flows
                          per scenario (held-out scenarios dashed)

Per-round values are noisy (every round draws other episodes): the plots show them thin, with a moving average on
top. Rounds that only trained the critic (warm-up) are shaded.
"""
import json
from pathlib import Path
from typing import Any

import numpy as np

from cc_ml.module import Module


# ------------------------------------------------------------------------------------------------------------------
# ccml rl-plots
# ------------------------------------------------------------------------------------------------------------------
def run(module: Module, args: Any) -> None:
    """ccml rl-plots <module>: draws the training-history plots of a run and prints their paths.

    Args:
        module: the module.
        args: the parsed command line of ccml rl-plots: run (default "main"), qat (plot the run's fine-tuning,
            <run>/qat/, instead of the float run).

    Raises:
        SystemExit: if the run folder has no log.csv (not a run, or no round finished yet).
    """
    folder = module.out / "rl" / (args.run or "main")
    if args.qat:
        folder = folder / "qat"
    if not (folder / "log.csv").is_file():
        raise SystemExit(f"{folder} has no log.csv: not an RL run, or no round finished yet")
    for path in plot_run(folder):
        print(f"plot: {path}")


# ------------------------------------------------------------------------------------------------------------------
# All plots of a run
# ------------------------------------------------------------------------------------------------------------------
def plot_run(folder: Path) -> list[Path]:
    """Draws every training-history plot of a run into <folder>/plots/.

    The evaluation plots are drawn only if the run has evaluation results. The PPO plot marks target_kl from the
    run's config.json, if present.

    Args:
        folder: the run folder (log.csv, and eval.csv, eval_scenarios.csv, config.json if present).

    Returns:
        The written files.
    """
    import pandas as pd

    out = folder / "plots"
    out.mkdir(exist_ok=True)
    log = pd.read_csv(folder / "log.csv")
    target_kl = None
    if (folder / "config.json").is_file():
        target_kl = json.loads((folder / "config.json").read_text()).get("ppo", {}).get("target_kl")
    paths = [training_reward(log, out / "training_reward.png"),
             training_ppo(log, target_kl, out / "training_ppo.png")]
    for name, plot in (("eval_cases", eval_cases), ("eval_scenarios", eval_scenarios)):
        f = folder / ("eval.csv" if name == "eval_cases" else "eval_scenarios.csv")
        if f.is_file() and f.stat().st_size:
            ev = pd.read_csv(f)
            if len(ev):
                paths.append(plot(ev, out / f"{name}.png"))
    return paths


# ------------------------------------------------------------------------------------------------------------------
# The plots
# ------------------------------------------------------------------------------------------------------------------
def training_reward(log: Any, out: Path) -> Path:
    """The reward and what it is made of, per round.

    Panels, top to bottom: the mean reward per decision; its throughput term (mean throughput per QP as a share of
    100G); its latency term (RTT / base RTT - 1); the ECN and NAK shares (ECN only enters the reward with a
    non-zero reward.ecn weight); the actions taken (mean, with the band of +- one standard deviation, which
    includes the exploration noise). A rising reward with a rising latency term means the policy buys throughput
    with queueing.

    Args:
        log: log.csv as a DataFrame.
        out: the PNG file.

    Returns:
        out.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = log["round"].to_numpy()
    fig, axes = plt.subplots(5, 1, figsize=(10, 13), sharex=True)
    _noisy(axes[0], r, log["reward"], "C0", "reward")
    axes[0].set_ylabel("reward per decision")
    _noisy(axes[1], r, log["throughput"], "C1", "throughput")
    axes[1].set_ylabel("throughput\n(share of 100G per QP)")
    _noisy(axes[2], r, log["latency"], "C3", "latency")
    axes[2].set_ylabel("latency term\n(RTT / base RTT - 1)")
    _noisy(axes[3], r, log["ecn"], "C2", "ACKs with ECN echo")
    _noisy(axes[3], r, log["nak"], "C4", "NAK share")
    axes[3].set_ylabel("share")
    axes[3].legend(fontsize=8)
    mean, std = log["action_mean"].to_numpy(), log["action_std"].to_numpy()
    axes[4].fill_between(r, mean - std, mean + std, color="C0", alpha=0.2, lw=0, label="mean +- std")
    axes[4].plot(r, mean, color="C0", lw=1.2, label="mean")
    axes[4].axhline(0, color="k", lw=0.6)
    axes[4].set_ylabel("action y\n(log2 rate factor)")
    axes[4].legend(fontsize=8)
    for ax in axes:
        _shade_warmup(ax, log)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("round")
    axes[0].set_title("Reward and its terms per round")
    return _save(fig, out)


def training_ppo(log: Any, target_kl: float | None, out: Path) -> Path:
    """PPO's own signals per round: is the learning healthy?

    Panels:
        approx KL          how far each update moved the policy; dashed: target_kl, above which the epochs of a round
                           stop early. Constantly at the target: the learning rate is high for the data
        explained variance how well the critic predicts the returns (1 = perfectly, 0 = no better than the mean).
                           Should rise to about 0.5 or more after the warm-up; near 0 means the advantages are noise
        sigma              the exploration noise exp(log_std): should fall slowly, not collapse early
        clip fraction      share of decisions whose probability ratio was clipped
        value loss         the critic's loss (log scale)
        policy loss        the clipped surrogate loss
        failed episodes    failed simulations per round (should be 0; see failures.jsonl)
        time               seconds per round: simulations (rollout) and total
    Values are NaN in critic-only rounds (no policy update); those rounds are shaded.

    Args:
        log: log.csv as a DataFrame.
        target_kl: ppo.target_kl of the run, or None.
        out: the PNG file.

    Returns:
        out.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = log["round"].to_numpy()
    fig, axes = plt.subplots(4, 2, figsize=(13, 12), sharex=True)
    (kl, ev), (sig, clip), (vloss, ploss), (eps, tim) = axes
    _noisy(kl, r, log["approx_kl"], "C0", "approx KL")
    if target_kl:
        kl.axhline(float(target_kl), color="k", ls="--", lw=0.8, label=f"target_kl {float(target_kl):g}")
        kl.legend(fontsize=8)
    kl.set_ylabel("approx KL")
    _noisy(ev, r, log["explained_variance"], "C1", "explained variance")
    ev.set_ylim(-1.05, 1.05)
    ev.axhline(0, color="k", lw=0.6)
    ev.set_ylabel("explained variance")
    sig.plot(r, np.exp(log["log_std"].to_numpy()), color="C2", lw=1.2)
    sig.set_ylabel("sigma (exploration)")
    _noisy(clip, r, log["clip_frac"], "C3", "clip fraction")
    clip.set_ylabel("clip fraction")
    _noisy(vloss, r, log["value_loss"], "C4", "value loss")
    if (log["value_loss"] > 0).any():
        vloss.set_yscale("log")
    vloss.set_ylabel("value loss")
    _noisy(ploss, r, log["policy_loss"], "C5", "policy loss")
    ploss.set_ylabel("policy loss")
    eps.bar(r, log["failed"].to_numpy(), color="C3", width=1.0)
    eps.set_ylim(0, max(1, int(log["failed"].max())) * 1.1)
    eps.set_ylabel(f"failed episodes (of {int(log['episodes'].median())})")
    tim.plot(r, log["t_total_s"], color="C0", lw=1, label="total")
    tim.plot(r, log["t_rollout_s"], color="C1", lw=1, label="simulations")
    tim.set_ylabel("seconds per round")
    tim.legend(fontsize=8)
    for ax in axes.flat:
        _shade_warmup(ax, log)
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("round")
    fig.suptitle("PPO per round")
    return _save(fig, out)


def eval_cases(ev: Any, out: Path) -> Path:
    """The periodic evaluation on the single-link cases ([[eval.cases]]) over the training.

    One line per case: utilization (share of the bottleneck used), mean queueing delay and its 99th percentile
    (log scale). The deterministic policy runs the same cases every time, so unlike the per-round values these are
    comparable between evaluations: the best checkpoint is where utilization is high without the queue growing.

    Args:
        ev: eval.csv as a DataFrame.
        out: the PNG file.

    Returns:
        out.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    metrics = [("utilization", "utilization", False), ("queue_delay_us", "mean queueing delay (us)", True),
               ("queue_delay_p99_us", "p99 queueing delay (us)", True)]
    _per_case(axes, ev, metrics, dashed=set())
    axes[0].set_title("Evaluation on the single-link cases")
    return _save(fig, out)


def eval_scenarios(ev: Any, out: Path) -> Path:
    """The periodic evaluation on the scenarios ([[eval.scenarios]]) over the training.

    One line per scenario case, held-out cases dashed: median and 99th-percentile flow completion slowdown (log
    scale), goodput, the 99th percentile of the largest switch queue, and the number of finished flows (slowdowns
    and goodput cover finished flows only: a drop here makes them look better than they are). A widening gap
    between trained and held-out cases means the policy overfits to the training scenarios.

    Args:
        ev: eval_scenarios.csv as a DataFrame.
        out: the PNG file.

    Returns:
        out.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(5, 1, figsize=(11, 15), sharex=True)
    metrics = [("fct_slowdown_p50", "median FCT slowdown", True), ("fct_slowdown_p99", "p99 FCT slowdown", True),
               ("goodput_gbps", "goodput (Gb/s)", False), ("queue_p99_kb", "p99 switch queue (KB)", True),
               ("flows", "finished flows", False)]
    held = set(ev.loc[ev.get("held_out", 0).astype(bool), "case"]) if "held_out" in ev else set()
    _per_case(axes, ev, metrics, dashed=held)
    axes[0].set_title("Evaluation on the scenarios (dashed: held out)")
    return _save(fig, out)


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def _noisy(ax: Any, r: np.ndarray, values: Any, color: str, label: str) -> None:
    """Plots a noisy per-round series thin, with a moving average (about 1/20 of the rounds, at least 1) on top."""
    v = values.astype(float)
    window = max(1, len(v) // 20)
    ax.plot(r, v.to_numpy(), color=color, lw=0.6, alpha=0.35)
    ax.plot(r, v.rolling(window, min_periods=1).mean().to_numpy(), color=color, lw=1.4, label=label)


def _shade_warmup(ax: Any, log: Any) -> None:
    """Shades the critic warm-up rounds (critic_only = 1), which update the critic only."""
    if "critic_only" not in log:
        return
    warm = log.loc[log["critic_only"].astype(float) > 0, "round"]
    if len(warm):
        ax.axvspan(warm.min() - 0.5, warm.max() + 0.5, color="0.85", alpha=0.6, lw=0)


def _per_case(axes: Any, ev: Any, metrics: list[tuple[str, str, bool]], dashed: set[str]) -> None:
    """Draws evaluation metrics over the rounds, one line per case, a panel per metric.

    Failed evaluations (status other than ok) are left out. A metric column the file lacks (an older run) leaves
    its panel empty. Where asked, a logarithmic scale (linear around 0) is used if the positive values span more
    than a factor of 20.

    Args:
        axes: one axis per metric.
        ev: eval.csv or eval_scenarios.csv as a DataFrame (round, case, status, metrics).
        metrics: (column, axis label, log scale) per panel.
        dashed: cases drawn dashed (held out).
    """
    ok = ev[ev["status"] == "ok"] if "status" in ev else ev
    cases = list(dict.fromkeys(ok["case"]))
    cmap = __import__("matplotlib").colormaps["tab20" if len(cases) > 10 else "tab10"]
    for ax, (col, label, log) in zip(axes, metrics):
        if col in ok:
            for i, case in enumerate(cases):
                c = ok[ok["case"] == case].sort_values("round")
                ax.plot(c["round"], c[col].astype(float), marker="o", ms=3, lw=1.2, color=cmap(i % cmap.N),
                        ls="--" if case in dashed else "-", label=case)
            pos = ok.loc[ok[col].astype(float) > 0, col].astype(float)
            if log and len(pos) and pos.max() / pos.min() > 20:
                # symlog: linear near 0, so cases with a value of 0 stay visible
                ax.set_yscale("symlog", linthresh=float(pos.min()))
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("round")
    axes[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))


def _save(fig: Any, out: Path) -> Path:
    """Saves a figure as PNG (tight layout, 110 dpi), closes it and returns the path."""
    import matplotlib.pyplot as plt

    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
