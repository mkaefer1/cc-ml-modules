"""The environment: episodes of the ns-3 scenario rdma_rl_link.

An episode is one simulation with one set of link parameters (EpisodeSpec, drawn from the ranges of rl.toml [env]).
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


def binary() -> Path:
    return NS3 / "build" / "examples" / "rdma_cc" / f"ns3.39-{SCENARIO}-optimized"


def build(jobs: int = 4) -> None:
    """Builds the scenario (and the modules compiled in by ccml sim). ns-3.39's ./ns3 needs Python <= 3.13: run it
    with this project's interpreter."""
    if not (OUT / "sim" / "cc_ml.cmake").is_file():
        sys.exit("out/sim/cc_ml.cmake missing: run `ccml sim` first (compiles the modules into ns-3)")
    print(f"building ns-3 {SCENARIO} (-j {jobs})", flush=True)
    cmd = [sys.executable, "./ns3", "build", "-j", str(jobs), SCENARIO]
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


def _uniform(rng: np.random.Generator, r: Any) -> float:
    if isinstance(r, (int, float)):
        return float(r)
    lo, hi = float(r[0]), float(r[1])
    return lo if hi <= lo else float(rng.uniform(lo, hi))


def sim_stop_s(module: Module, decisions: int, senders: int, start_gap_us: float) -> float:
    return ((decisions + 2) * infer_interval_ns(module) + 20000.0) * 1e-9 + (senders - 1) * start_gap_us * 1e-6


def sample_spec(module: Module, env: dict[str, Any], rng: np.random.Generator) -> EpisodeSpec:
    """One episode's parameters from the ranges of rl.toml [env]"""
    bott = _uniform(rng, env["bottleneck_gbps"])
    kmin = _uniform(rng, env["kmin_kb"])
    senders = int(env["senders"])
    gap = _uniform(rng, env["start_gap_us"])
    init = _uniform(rng, env["init_rate_frac"]) * bott * 1000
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
        sim_stop_s=sim_stop_s(module, int(env["decisions"]), senders, gap),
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


def run_episode(spec: EpisodeSpec, ctrl: Controller, out: Path, log: bool = True, samples: bool = False,
                timeout_s: float = 3600) -> dict[str, Any]:
    """Runs one simulation into out/. Returns link.json plus status."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    args = [str(binary()), f"--outDir={out}", *spec.args(), *ctrl.args(log),
            f"--sampleNs={4096 if samples else 0}"]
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
    info = json.loads((out / "link.json").read_text())
    info["status"] = "ok"
    return info


def episodes_per_round(steps: int, decisions: int, senders: int) -> int:
    return max(1, math.ceil(steps / max(1, (decisions - 2) * senders)))
