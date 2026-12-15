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

SCENARIO = "rdma_rl_link"
CLOCK_PERIOD_NS = 4.0
LINE_RATE_MBPS = 100000


def binary(scenario: str = SCENARIO) -> Path:
    return NS3 / "build" / "examples" / "rdma_cc" / f"ns3.39-{scenario}-optimized"


def scenarios_of(cfg: dict[str, Any]) -> list[str]:
    """Every ns-3 scenario a configuration runs (training, held out, evaluation)"""
    sc = cfg.get("scenarios", {})
    names = [SCENARIO, *sc.get("train", []), *sc.get("held_out", [])]
    names += [c["scenario"] for c in cfg.get("eval", {}).get("scenarios", [])]
    return list(dict.fromkeys(names))


def build(jobs: int = 4, scenarios: list[str] | None = None) -> None:
    """Builds the scenarios (and the modules compiled in by ccml sim). ns-3.39's ./ns3 needs Python <= 3.13: run it
    with this project's interpreter."""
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


def infer_interval_ns(module: Module) -> float:
    """The feature set's INFER_INTERVAL (cycles) in ns"""
    m = re.search(r"INFER_INTERVAL\s*=\s*(\d+)", module.features_header.read_text())
    if not m:
        raise SystemExit(f"{module.features_header}: no INFER_INTERVAL")
    return int(m.group(1)) * CLOCK_PERIOD_NS


@dataclass
class EpisodeSpec:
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
    """An rdma_cc scenario of the dataset: its own topology, flows and duration"""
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
        a = [f"--run={self.seed}", f"--linkDelay={self.link_delay_us * 1000:.0f}ns", f"--kmin={self.kmin_kb}",
             f"--kmax={self.kmax_kb}", f"--pmax={self.pmax:.4g}", f"--logs={'true' if self.logs else 'false'}"]
        if self.init_rate_mbps:
            a.append(f"--initRate={self.init_rate_mbps}")
        if self.sim_stop_s:
            a.append(f"--simStop={self.sim_stop_s:.9g}")
        return a


Spec = EpisodeSpec | ScenarioSpec


def _uniform(rng: np.random.Generator, r: Any) -> float:
    if isinstance(r, (int, float)):
        return float(r)
    lo, hi = float(r[0]), float(r[1])
    return lo if hi <= lo else float(rng.uniform(lo, hi))


def sim_stop_s(module: Module, decisions: int, senders: int, start_gap_us: float) -> float:
    return ((decisions + 2) * infer_interval_ns(module) + 20000.0) * 1e-9 + (senders - 1) * start_gap_us * 1e-6


def _capacity_steps(env: dict[str, Any], rng: np.random.Generator, duration_us: float) -> str:
    """--capacity of rdma_rl_link: env.capacity_changes changes at random times to rates of env.bottleneck_gbps"""
    lo, hi = (int(v) for v in env["capacity_changes"])
    n = int(rng.integers(lo, hi + 1))
    times = np.sort(rng.uniform(0.1, 0.9, n)) * duration_us
    return ",".join(f"{t:.0f}:{_uniform(rng, env['bottleneck_gbps']):.4g}Gbps" for t in times)


def _sample_scenario(env: dict[str, Any], sc: dict[str, Any], rng: np.random.Generator) -> ScenarioSpec:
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


def sample_spec(module: Module, env: dict[str, Any], rng: np.random.Generator,
                scenarios: dict[str, Any] | None = None) -> Spec:
    """One episode: an rdma_cc scenario with probability env.scenario_share (when [scenarios].train is set),
    otherwise rdma_rl_link with parameters from the ranges of rl.toml [env]"""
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


def scenario_case_spec(case: dict[str, Any]) -> ScenarioSpec:
    """An evaluation scenario of rl.toml [[eval.scenarios]]"""
    return ScenarioSpec(
        scenario=case["scenario"], seed=int(case.get("seed", 1)),
        link_delay_us=float(case.get("link_delay_us", 2.0)), kmin_kb=int(case.get("kmin_kb", 50)),
        kmax_kb=int(case.get("kmax_kb", 250)), pmax=float(case.get("pmax", 0.5)),
        sim_stop_s=float(case.get("sim_stop_ms", 0.0)) * 1e-3, logs=True,
    )


def case_spec(module: Module, case: dict[str, Any], env: dict[str, Any]) -> EpisodeSpec:
    """An evaluation case of rl.toml [[eval.cases]]: fixed values, the rest from [env] (range midpoints)"""
    def mid(r: Any) -> float:
        return float(r) if isinstance(r, (int, float)) else (float(r[0]) + float(r[1])) / 2

    def parse_rate(s: str) -> float:
        m = re.fullmatch(r"([\d.]+)\s*([GM])bps", s)
        if not m:
            raise SystemExit(f"eval case {case['name']}: rate '{s}', expected e.g. 40Gbps")
        return float(m.group(1)) * (1.0 if m.group(2) == "G" else 1e-3)

    def parse_delay(s: str) -> float:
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


@dataclass
class Controller:
    """Who decides the rate: DCQCN (module None), a module's network (policy None) or a policy file"""
    label: str
    module: str | None = None
    policy: Path | None = None
    sample: bool = False

    def args(self, log: bool) -> list[str]:
        if self.module is None:
            return []
        a = [f"--ccModule={self.module}", f"--policy={self.policy or 'network'}"]
        if self.sample:
            a.append("--policySample=true")
        if log:
            a.append("--ccLog=true")
        return a


def run_episode(spec: Spec, ctrl: Controller, out: Path, log: bool = True, samples: bool = False,
                timeout_s: float = 3600) -> dict[str, Any]:
    """Runs one simulation into out/. Returns the link (link.json of rdma_rl_link; for an rdma_cc scenario its
    params.json with bottleneck_bps 0 and base_rtt_ns None: unknown) plus status."""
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


def episodes_per_round(steps: int, env: dict[str, Any], scenarios: dict[str, Any] | None = None) -> int:
    """Episodes for about `steps` decisions: a link episode gives (decisions - 2) x senders, a scenario episode
    (capped) env.max_steps_per_episode"""
    link = max(1, (int(env["decisions"]) - 2) * int(env["senders"]))
    share = float(env.get("scenario_share", 0.0)) if scenarios and scenarios.get("train") else 0.0
    per_ep = (1 - share) * link + share * int(env.get("max_steps_per_episode", 2048))
    return max(1, math.ceil(steps / per_ep))
