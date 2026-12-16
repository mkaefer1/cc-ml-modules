"""The environment: episodes of ns-3 scenarios.

An episode is one simulation. Two kinds, mixed by rl.toml env.scenario_share:

- EpisodeSpec: rdma_rl_link, one bottleneck whose rate, delay, ECN settings and start rate are drawn from the
  ranges of [env], optionally with capacity steps during the episode;
- ScenarioSpec: one of the rdma_cc scenarios of the dataset (incast, all-to-all, rings, flows that come and go,
  ...) from [scenarios].train, with a link delay from [scenarios].link_delays_us and ECN settings from [env].
  [scenarios].held_out and held_out_link_delays_us are never trained on (as in behaviour cloning's test split);
  ccml rl-eval runs them ([[eval.scenarios]]).

The simulation runs the module in CC mode 12 with the policy file of the current round, samples actions around
the policy's mean and logs every decision (decisions.bin, see transitions.py). Episodes are independent processes,
so a round runs many of them in parallel.
"""
import json
import math
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cc_ml.module import Module
from cc_ml.paths import NS3, OUT


# ------------------------------------------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------------------------------------------
# The ns-3 scenario of the single-link episodes (examples/rdma_cc/rdma_rl_link.cc).
SCENARIO = "rdma_rl_link"

# Coyote's network clock period in ns (250 MHz): converts the feature set's cycle counts to time.
CLOCK_PERIOD_NS = 4.0

# Line rate of the hosts (100G) in Mb/s, the upper limit of every start rate.
LINE_RATE_MBPS = 100000


# ------------------------------------------------------------------------------------------------------------------
# Episodes and controllers
# ------------------------------------------------------------------------------------------------------------------
@dataclass
class EpisodeSpec:
    """One single-link episode: the parameters of a run of rdma_rl_link.

    Created by sample_spec (training, random) or case_spec (evaluation, from [[eval.cases]]). args() turns it into
    the scenario's command-line options; run_episode adds the output folder and the controller.

    Attributes:
        seed: ns-3 run number (random seed of the ECN marking and of the policy's sampling).
        bottleneck_gbps: rate of the bottleneck link at the start (Gb/s).
        link_delay_us: propagation delay of every link (us); the base RTT is about 4 x this plus serialization.
        kmin_kb, kmax_kb, pmax: the switch's ECN marking: probability 0 below Kmin, rising to pmax at Kmax (KB).
        init_rate_mbps: start rate of every QP (Mb/s); 0 = line rate.
        window_pkts: packets in flight per QP (Coyote: 64).
        senders: number of senders sharing the bottleneck.
        start_gap_us: sender i starts i x start_gap_us after the first.
        sim_stop_s: end of the simulation (s).
        capacity: changes of the bottleneck rate during the run, "t_us:rate,..." (e.g. "2000:25Gbps"); empty = none.
        extra: further command-line options, passed on unchanged.
        scenario: the ns-3 scenario (always rdma_rl_link; lets run_episode treat both kinds of spec alike).
    """
    seed: int
    bottleneck_gbps: float
    link_delay_us: float
    kmin_kb: int
    kmax_kb: int
    pmax: float
    init_rate_mbps: int            # 0: line rate
    window_pkts: int
    senders: int
    start_gap_us: float
    sim_stop_s: float
    capacity: str = ""
    extra: list[str] = field(default_factory=list)
    scenario: str = SCENARIO

    def args(self) -> list[str]:
        """The episode as rdma_rl_link command-line options, without --outDir and the controller's options.

        Returns:
            --run, --bottleneck, --linkDelay, --kmin, --kmax, --pmax, --window, --senders, --startGap and --simStop;
            --initRate and --capacity only when set; then extra.
        """
        a = [f"--run={self.seed}", f"--bottleneck={self.bottleneck_gbps:.6g}Gbps",
             f"--linkDelay={self.link_delay_us * 1000:.0f}ns", f"--kmin={self.kmin_kb}", f"--kmax={self.kmax_kb}",
             f"--pmax={self.pmax:.4g}", f"--window={self.window_pkts}", f"--senders={self.senders}",
             f"--startGap={self.start_gap_us:.6g}", f"--simStop={self.sim_stop_s:.9g}"]
        if self.init_rate_mbps:
            a.append(f"--initRate={self.init_rate_mbps}")
        if self.capacity:
            a.append(f"--capacity={self.capacity}")
        return a + self.extra


@dataclass
class ScenarioSpec:
    """One rdma_cc scenario episode: a scenario of the dataset sweep, with its own topology, flows and duration.

    Created by sample_spec (training: a scenario of [scenarios].train) or scenario_case_spec (evaluation, from
    [[eval.scenarios]]). Unlike EpisodeSpec, the scenario fixes the link rates and the flows; only the link delay,
    the ECN settings, the start rate and the seed are chosen.

    Attributes:
        scenario: ns-3 example name, e.g. "rdma_many_to_one" (the names of sweeps/dcqcn_base.toml).
        seed: ns-3 run number (random seed).
        link_delay_us: propagation delay of every link (us).
        kmin_kb, kmax_kb, pmax: the switches' ECN marking (see EpisodeSpec).
        init_rate_mbps: start rate of every QP (Mb/s); 0 = line rate.
        sim_stop_s: end of the simulation (s); 0 = the scenario's own end (50 to 350 ms).
        logs: write the scenario's queue, per-packet and DCQCN-state CSVs (about 300 MB per run). Off for training;
            the evaluation reads the queue log.
    """
    scenario: str
    seed: int
    link_delay_us: float
    kmin_kb: int
    kmax_kb: int
    pmax: float
    init_rate_mbps: int = 0        # 0: line rate
    sim_stop_s: float = 0.0        # 0: the scenario's own end
    logs: bool = False             # queue, per-packet and DCQCN CSVs (~300 MB per run; evaluation needs the queue)

    def args(self) -> list[str]:
        """The episode as the scenario's command-line options, without --outDir and the controller's options.

        Returns:
            --run, --linkDelay, --kmin, --kmax, --pmax and --logs; --initRate and --simStop only when set.
        """
        a = [f"--run={self.seed}", f"--linkDelay={self.link_delay_us * 1000:.0f}ns", f"--kmin={self.kmin_kb}",
             f"--kmax={self.kmax_kb}", f"--pmax={self.pmax:.4g}", f"--logs={'true' if self.logs else 'false'}"]
        if self.init_rate_mbps:
            a.append(f"--initRate={self.init_rate_mbps}")
        if self.sim_stop_s:
            a.append(f"--simStop={self.sim_stop_s:.9g}")
        return a


Spec = EpisodeSpec | ScenarioSpec


@dataclass
class Controller:
    """Who decides the sending rate in a simulation.

    Three kinds:
      - DCQCN, ns-3's implementation with Coyote's parameters (module None): the expert, for comparison;
      - a module's converted network (module set, policy None): ns-3 runs the module's C++ with its hls4ml
        network, bit-exact with the FPGA;
      - a policy file written by ccml rl or ccml rl-qat (module and policy set): the module's C++ with the policy
        as its model.

    Attributes:
        label: the name in results, logs and plots (e.g. "dcqcn", "rl_general_network", "policy").
        module: the cc-ml-modules module to run in CC mode 12; None = DCQCN.
        policy: an MLP file that replaces the module's network; None = the network.
        sample: sample the action around the policy's mean (training) instead of taking the mean (evaluation).
    """
    label: str
    module: str | None = None
    policy: Path | None = None
    sample: bool = False

    def args(self, log: bool) -> list[str]:
        """The controller as command-line options of an ns-3 scenario.

        Args:
            log: let the module log every decision to decisions.bin (--ccLog; training needs it).

        Returns:
            No options for DCQCN. Otherwise --ccModule and --policy (a file, or "network"), plus --policySample and
            --ccLog when asked for.
        """
        if self.module is None:
            return []
        a = [f"--ccModule={self.module}", f"--policy={self.policy or 'network'}"]
        if self.sample:
            a.append("--policySample=true")
        if log:
            a.append("--ccLog=true")
        return a


# ------------------------------------------------------------------------------------------------------------------
# Building ns-3
# ------------------------------------------------------------------------------------------------------------------
def build(jobs: int = 4, scenarios: list[str] | None = None) -> None:
    """Builds the ns-3 scenarios that a training or an evaluation runs, with the modules compiled in.

    The modules are compiled into ns-3 through out/sim/cc_ml.cmake, written by ccml sim. If the build fails (a new
    scenario, or a first cc_ml.cmake), ns-3 is configured once and the build retried; the second attempt shows its
    output. ns-3.39's ./ns3 script needs Python 3.13 or older, so it runs with this project's interpreter.

    Args:
        jobs: parallel compile jobs.
        scenarios: the ns-3 targets to build (see scenarios_of); default rdma_rl_link only.

    Raises:
        SystemExit: if out/sim/cc_ml.cmake is missing or the build fails.
    """
    if not (OUT / "sim" / "cc_ml.cmake").is_file():
        sys.exit("out/sim/cc_ml.cmake missing: run `ccml sim` first (compiles the modules into ns-3)")
    targets = scenarios or [SCENARIO]
    print(f"building ns-3 {' '.join(targets)} (-j {jobs})", flush=True)
    cmd = [sys.executable, "./ns3", "build", "-j", str(jobs), *targets]
    if subprocess.run(cmd, cwd=NS3, stdout=subprocess.DEVNULL).returncode != 0:
        # a new scenario or a first cc_ml.cmake needs a configure
        subprocess.run([sys.executable, "./ns3", "configure"], cwd=NS3, stdout=subprocess.DEVNULL, check=False)
        if subprocess.run(cmd, cwd=NS3).returncode != 0:
            sys.exit("ns-3 build failed")


def scenarios_of(cfg: dict[str, Any]) -> list[str]:
    """Every ns-3 scenario a configuration may run: rdma_rl_link, the training and held-out scenarios, and those
    of [[eval.scenarios]].

    Args:
        cfg: an RL configuration (rl.toml or a run's config.json).

    Returns:
        The scenario names without duplicates, rdma_rl_link first: the targets for build.
    """
    sc = cfg.get("scenarios", {})
    names = [SCENARIO, *sc.get("train", []), *sc.get("held_out", [])]
    names += [c["scenario"] for c in cfg.get("eval", {}).get("scenarios", [])]
    return list(dict.fromkeys(names))


# ------------------------------------------------------------------------------------------------------------------
# Sampling episodes (training) and evaluation episodes
# ------------------------------------------------------------------------------------------------------------------
def sample_spec(module: Module, env: dict[str, Any], rng: np.random.Generator,
                scenarios: dict[str, Any] | None = None) -> Spec:
    """Draws one training episode.

    With probability env.scenario_share (if [scenarios].train is not empty) the episode is an rdma_cc scenario (see
    _sample_scenario). Otherwise it is a single link (rdma_rl_link) with each parameter drawn uniformly from its range
    in [env]: bottleneck rate, link delay, ECN Kmin, Kmax as a factor of Kmin, pmax, start rate as a fraction of the
    bottleneck (at most line rate), and the gap between the senders' starts. With probability
    env.capacity_change_prob the bottleneck rate also changes during the episode (see _capacity_steps). A single-link
    episode lasts env.decisions decision intervals per sender (see sim_stop_s).

    Args:
        module: the module being trained (its feature set fixes the decision interval).
        env: the [env] section.
        rng: the run's random generator. Every draw comes from it, so a seeded run is reproducible.
        scenarios: the [scenarios] section; None, or no train list: single links only (the toy model).

    Returns:
        An EpisodeSpec or a ScenarioSpec.
    """
    share = float(env.get("scenario_share", 0.0))
    if scenarios and scenarios.get("train") and share > 0 and rng.random() < share:
        return _sample_scenario(env, scenarios, rng)
    bott = _uniform(rng, env["bottleneck_gbps"])
    kmin = _uniform(rng, env["kmin_kb"])
    senders = int(env["senders"])
    gap = _uniform(rng, env["start_gap_us"])
    init = _uniform(rng, env["init_rate_frac"]) * bott * 1000
    stop = sim_stop_s(module, int(env["decisions"]), senders, gap)
    capacity = ""
    if float(env.get("capacity_change_prob", 0.0)) > rng.random():
        capacity = _capacity_steps(env, rng, stop * 1e6)
    return EpisodeSpec(
        seed=int(rng.integers(1, 2**31 - 1)),
        bottleneck_gbps=bott,
        link_delay_us=_uniform(rng, env["link_delay_us"]),
        kmin_kb=max(1, round(kmin)),
        kmax_kb=max(2, round(kmin * _uniform(rng, env["kmax_factor"]))),
        pmax=_uniform(rng, env["pmax"]),
        init_rate_mbps=int(min(init, LINE_RATE_MBPS)),
        window_pkts=int(env["window_pkts"]),
        senders=senders,
        start_gap_us=gap,
        sim_stop_s=stop,
        capacity=capacity,
    )


def episodes_per_round(steps: int, env: dict[str, Any], scenarios: dict[str, Any] | None = None) -> int:
    """How many episodes give about `steps` decisions: the number of episodes of a PPO round.

    A single-link episode yields about (env.decisions - 2) usable decisions per sender. A scenario episode logs far
    more, but only env.max_steps_per_episode of them are kept (see rollout._segments). With a mixture the decisions
    per episode are averaged, weighted by env.scenario_share.

    Args:
        steps: decisions wanted per round (ppo.steps_per_round).
        env: the [env] section.
        scenarios: the [scenarios] section; None, or no train list: single links only.

    Returns:
        The number of episodes, at least 1.
    """
    link = max(1, (int(env["decisions"]) - 2) * int(env["senders"]))
    share = float(env.get("scenario_share", 0.0)) if scenarios and scenarios.get("train") else 0.0
    per_ep = (1 - share) * link + share * int(env.get("max_steps_per_episode", 2048))
    return max(1, math.ceil(steps / per_ep))


def case_spec(module: Module, case: dict[str, Any], env: dict[str, Any]) -> EpisodeSpec:
    """The single-link episode of an evaluation case of [[eval.cases]].

    Values given in the case are used. The ECN settings default to the middle of their training range in [env];
    everything else to fixed values: bottleneck 100 Gbps, link delay 2 us, one sender, start at line rate, seed 1.
    Rates are written like "40Gbps" or "500Mbps", delays like "2us" or "500ns". The case lasts env.decisions
    decision intervals, or sim_stop_ms if given.

    Args:
        module: the module (its decision interval sets the default duration).
        case: one [[eval.cases]] table; needs "name".
        env: the [env] section.

    Returns:
        The EpisodeSpec; the same for the same case every time.

    Raises:
        SystemExit: if a rate or a delay cannot be parsed.
    """
    def mid(r: Any) -> float:
        """The middle of a range [lo, hi], or the value itself if it is a single number."""
        return float(r) if isinstance(r, (int, float)) else (float(r[0]) + float(r[1])) / 2

    def parse_rate(s: str) -> float:
        """A rate like "40Gbps" or "500Mbps" in Gb/s."""
        m = re.fullmatch(r"([\d.]+)\s*([GM])bps", s)
        if not m:
            raise SystemExit(f"eval case {case['name']}: rate '{s}', expected e.g. 40Gbps")
        return float(m.group(1)) * (1.0 if m.group(2) == "G" else 1e-3)

    def parse_delay(s: str) -> float:
        """A delay like "2us" or "500ns" in us."""
        m = re.fullmatch(r"([\d.]+)\s*(us|ns)", s)
        if not m:
            raise SystemExit(f"eval case {case['name']}: delay '{s}', expected e.g. 2us")
        return float(m.group(1)) * (1.0 if m.group(2) == "us" else 1e-3)

    bott = parse_rate(case.get("bottleneck", "100Gbps"))
    kmin = float(case.get("kmin_kb", mid(env["kmin_kb"])))
    senders = int(case.get("senders", 1))
    gap = float(case.get("start_gap_us", 0.0))
    stop = (float(case["sim_stop_ms"]) * 1e-3 if "sim_stop_ms" in case
            else sim_stop_s(module, int(env["decisions"]), senders, gap))
    frac = case.get("init_rate_frac")
    return EpisodeSpec(
        seed=int(case.get("seed", 1)),
        bottleneck_gbps=bott,
        link_delay_us=parse_delay(case.get("link_delay", "2us")),
        kmin_kb=round(kmin),
        kmax_kb=round(float(case.get("kmax_kb", kmin * mid(env["kmax_factor"])))),
        pmax=float(case.get("pmax", mid(env["pmax"]))),
        init_rate_mbps=0 if frac is None else int(min(float(frac) * bott * 1000, LINE_RATE_MBPS)),
        window_pkts=int(case.get("window_pkts", env["window_pkts"])),
        senders=senders,
        start_gap_us=gap,
        sim_stop_s=stop,
        capacity=case.get("capacity", ""),
    )


def scenario_case_spec(case: dict[str, Any]) -> ScenarioSpec:
    """The scenario episode of an evaluation case of [[eval.scenarios]].

    Defaults for what the case leaves out: link delay 2 us, ECN Kmin 50 KB, Kmax 250 KB, pmax 0.5 (the first ECN
    setting of the dataset sweep), seed 1, the scenario's own duration. The scenario's logs are on: the evaluation
    reads its queue log.

    Args:
        case: one [[eval.scenarios]] table; needs "scenario".

    Returns:
        The ScenarioSpec.
    """
    return ScenarioSpec(
        scenario=case["scenario"], seed=int(case.get("seed", 1)),
        link_delay_us=float(case.get("link_delay_us", 2.0)), kmin_kb=int(case.get("kmin_kb", 50)),
        kmax_kb=int(case.get("kmax_kb", 250)), pmax=float(case.get("pmax", 0.5)),
        sim_stop_s=float(case.get("sim_stop_ms", 0.0)) * 1e-3, logs=True,
    )


# ------------------------------------------------------------------------------------------------------------------
# Running an episode
# ------------------------------------------------------------------------------------------------------------------
def run_episode(spec: Spec, ctrl: Controller, out: Path, log: bool = True, samples: bool = False,
                timeout_s: float = 3600) -> dict[str, Any]:
    """Runs one simulation in its own folder, and returns what the reward and the evaluation need to know about it.

    The folder is emptied first. episode.json records the spec, the controller and the exact command line;
    stdout.txt the simulation's output. The simulation is a separate process; callers run several at once from
    threads (see rollout.run_round).

    Args:
        spec: the episode (single link or scenario).
        ctrl: who decides the rate.
        out: the run folder; created, or emptied if it exists.
        log: let the module log every decision to decisions.bin (training).
        samples: let rdma_rl_link write samples.csv every 4096 ns (evaluation metrics and plots); ignored for
            scenarios.
        timeout_s: wall-clock limit of the simulation (s).

    Returns:
        For rdma_rl_link the contents of its link.json (bottleneck_bps, base_rtt_ns, window_bytes, senders, ...);
        for a scenario its params.json with bottleneck_bps 0 and base_rtt_ns None (neither is known). Plus "status":
        "ok". A failed run returns only "status": "timeout" or "exit <code>: <last output lines>".
    """
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    args = [str(binary(spec.scenario)), f"--outDir={out}", *spec.args(), *ctrl.args(log)]
    if isinstance(spec, EpisodeSpec):
        args.append(f"--sampleNs={4096 if samples else 0}")
    (out / "episode.json").write_text(json.dumps({"spec": asdict(spec), "controller": ctrl.label,
                                                   "args": args}, indent=1, default=str) + "\n")
    try:
        proc = subprocess.run(args, cwd=out, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    (out / "stdout.txt").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
        return {"status": f"exit {proc.returncode}: {' | '.join(tail)}"}
    if isinstance(spec, EpisodeSpec):
        info = json.loads((out / "link.json").read_text())
    else:
        info = json.loads((out / "params.json").read_text())
        info.update({"scenario": spec.scenario, "bottleneck_bps": 0.0, "base_rtt_ns": None})
    info["status"] = "ok"
    return info


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def _sample_scenario(env: dict[str, Any], sc: dict[str, Any], rng: np.random.Generator) -> ScenarioSpec:
    """Draws one rdma_cc scenario episode.

    The scenario is drawn from [scenarios].train and the link delay from [scenarios].link_delays_us (both uniformly
    from the lists), the ECN settings from the ranges of [env], the start rate from [scenarios].init_rate_frac (a
    fraction of line rate).

    Args:
        env: the [env] section (ECN ranges).
        sc: the [scenarios] section.
        rng: the run's random generator.

    Returns:
        The ScenarioSpec, with logs off.
    """
    kmin = _uniform(rng, env["kmin_kb"])
    return ScenarioSpec(
        scenario=str(rng.choice(sc["train"])),
        seed=int(rng.integers(1, 2**31 - 1)),
        link_delay_us=float(rng.choice(sc["link_delays_us"])),
        kmin_kb=max(1, round(kmin)),
        kmax_kb=max(2, round(kmin * _uniform(rng, env["kmax_factor"]))),
        pmax=_uniform(rng, env["pmax"]),
        init_rate_mbps=int(_uniform(rng, sc["init_rate_frac"]) * LINE_RATE_MBPS),
    )


def _capacity_steps(env: dict[str, Any], rng: np.random.Generator, duration_us: float) -> str:
    """Draws the bottleneck rate changes of a single-link episode, as rdma_rl_link's --capacity option.

    The number of changes is drawn from env.capacity_changes ([min, max]). Each change happens at a random time
    between 10 % and 90 % of the episode and sets a rate drawn from env.bottleneck_gbps.

    Args:
        env: the [env] section.
        rng: the run's random generator.
        duration_us: length of the episode (us).

    Returns:
        The changes as "t_us:rate,...", e.g. "1589:87Gbps,4517:56.44Gbps".
    """
    lo, hi = (int(v) for v in env["capacity_changes"])
    n = int(rng.integers(lo, hi + 1))
    times = np.sort(rng.uniform(0.1, 0.9, n)) * duration_us
    return ",".join(f"{t:.0f}:{_uniform(rng, env['bottleneck_gbps']):.4g}Gbps" for t in times)


def sim_stop_s(module: Module, decisions: int, senders: int, start_gap_us: float) -> float:
    """End time of a single-link simulation that gives each sender `decisions` decisions.

    (decisions + 2) decision intervals, plus 20 us for the start, plus the later starts of the other senders.

    Args:
        module: the module (its feature set's decision interval).
        decisions: decision intervals per sender (env.decisions).
        senders: number of senders.
        start_gap_us: gap between the senders' starts (us).

    Returns:
        The --simStop value in seconds.
    """
    return ((decisions + 2) * infer_interval_ns(module) + 20000.0) * 1e-9 + (senders - 1) * start_gap_us * 1e-6


def infer_interval_ns(module: Module) -> float:
    """The decision interval of the module's feature set in ns.

    INFER_INTERVAL (in cycles) is read from the feature set's header and multiplied by the clock period: 4096
    cycles x 4 ns = 16384 ns for general_v1.

    Args:
        module: the module.

    Returns:
        The interval in ns.

    Raises:
        SystemExit: if the header defines no INFER_INTERVAL.
    """
    m = re.search(r"INFER_INTERVAL\s*=\s*(\d+)", module.features_header.read_text())
    if not m:
        raise SystemExit(f"{module.features_header}: no INFER_INTERVAL")
    return int(m.group(1)) * CLOCK_PERIOD_NS


def _uniform(rng: np.random.Generator, r: Any) -> float:
    """Draws a value uniformly from a range of rl.toml, or returns a fixed value.

    Args:
        rng: the random generator.
        r: [lo, hi], a range (if hi <= lo: lo, without a draw), or a single number (fixed, without a draw).

    Returns:
        The value as float.
    """
    if isinstance(r, (int, float)):
        return float(r)
    lo, hi = float(r[0]), float(r[1])
    return lo if hi <= lo else float(rng.uniform(lo, hi))


def binary(scenario: str = SCENARIO) -> Path:
    """Path of a scenario's executable in ns-3's optimized build.

    Args:
        scenario: ns-3 example name.

    Returns:
        ns3/simulator/ns-3.39/build/examples/rdma_cc/ns3.39-<scenario>-optimized.
    """
    return NS3 / "build" / "examples" / "rdma_cc" / f"ns3.39-{scenario}-optimized"
