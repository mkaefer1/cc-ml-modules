"""One round of experience: episodes in parallel (ns-3 processes), read into trajectories with rewards.

An rdma_cc scenario episode logs tens of thousands of decisions (9 to 80 QPs for 50 to 350 ms). Rewards are
computed on whole trajectories, then the trajectories are cut into segments of env.segment decisions and a random
choice of segments up to env.max_steps_per_episode is kept: many scenarios per round instead of a few, each
contributing a sample. A segment that does not end its trajectory is truncated (PPO bootstraps from the value of
the next state).
"""
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cc_ml.rl import env as rl_env
from cc_ml.rl.reward import reward
from cc_ml.rl.transitions import Trajectory, read_log, trajectories


@dataclass
class Episode:
    spec: rl_env.Spec
    link: dict[str, Any]
    trajs: list[Trajectory]
    rewards: list[np.ndarray]
    comps: list[dict[str, np.ndarray]]
    context: np.ndarray            # critic context: [bottleneck / 100G (0: a scenario), base RTT / 20 us]


@dataclass
class Round:
    episodes: list[Episode] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)

    @property
    def steps(self) -> int:
        return sum(len(t.act) for e in self.episodes for t in e.trajs)


def context_of(link: dict[str, Any]) -> np.ndarray:
    return np.array([link["bottleneck_bps"] / 100e9, link["base_rtt_ns"] / 20000.0], dtype=np.float32)


def _segments(trajs: list[Trajectory], rewards: list[np.ndarray], comps: list[dict[str, np.ndarray]],
              seg: int, budget: int, rng: np.random.Generator
              ) -> tuple[list[Trajectory], list[np.ndarray], list[dict[str, np.ndarray]]]:
    """At most `budget` decisions in segments of up to `seg`, chosen at random"""
    if sum(len(t.act) for t in trajs) <= budget:
        return trajs, rewards, comps
    pieces = [(i, a) for i, t in enumerate(trajs) for a in range(0, len(t.act), seg)]
    order = rng.permutation(len(pieces))
    out_t, out_r, out_c = [], [], []
    left = budget
    for k in order:
        i, a = pieces[k]
        t = trajs[i]
        b = min(a + seg, len(t.act))
        if b - a > left:
            continue
        left -= b - a
        last = b == len(t.act)
        out_t.append(Trajectory(
            key=t.key, obs=t.obs[a:b], mu=t.mu[a:b], act=t.act[a:b], rate_mbps=t.rate_mbps[a:b],
            stats=t.stats[a:b], t_ns=t.t_ns[a:b], last_obs=t.last_obs if last else t.obs[b],
            terminal=t.terminal and last))
        out_r.append(rewards[i][a:b])
        out_c.append({k2: v[a:b] for k2, v in comps[i].items()})
        if left <= 0:
            break
    return out_t, out_r, out_c


def collect(out: Path, spec: rl_env.Spec, ctrl: rl_env.Controller, wr: dict[str, Any], keep: bool,
            env: dict[str, Any] | None = None) -> Episode | str:
    info = rl_env.run_episode(spec, ctrl, out, log=True, samples=False)
    if info["status"] != "ok":
        return f"{out.name}: {info['status']}"
    try:
        rec, _ = read_log(out / "decisions.bin")
        trajs = trajectories(rec)
    except (OSError, ValueError) as e:
        return f"{out.name}: {e}"
    if not keep:
        shutil.rmtree(out, ignore_errors=True)
    if not trajs:
        return f"{out.name}: no decisions"
    rewards, comps = [], []
    for t in trajs:
        r, c = reward(t, info, wr)
        rewards.append(r)
        comps.append(c)
    if not info.get("base_rtt_ns"):
        # a scenario: the typical base RTT of its QPs (for the critic context only)
        bases = [float(t.stats["rtt_min_ns"][t.stats["n_rtt"] > 0].min()) for t in trajs
                 if (t.stats["n_rtt"] > 0).any()]
        info["base_rtt_ns"] = float(np.median(bases)) if bases else 0.0
    if isinstance(spec, rl_env.ScenarioSpec) and env is not None:
        trajs, rewards, comps = _segments(trajs, rewards, comps, int(env["segment"]),
                                          int(env["max_steps_per_episode"]), np.random.default_rng(spec.seed))
    return Episode(spec, info, trajs, rewards, comps, context_of(info))


def run_round(folder: Path, specs: list[rl_env.Spec], ctrl: rl_env.Controller, wr: dict[str, Any],
              jobs: int, keep: bool = False, env: dict[str, Any] | None = None) -> Round:
    folder.mkdir(parents=True, exist_ok=True)
    jobs = jobs or os.cpu_count() or 1
    rnd = Round()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(collect, folder / f"ep_{i:04d}", s, ctrl, wr, keep, env) for i, s in enumerate(specs)]
        for f in futures:
            res = f.result()
            if isinstance(res, str):
                rnd.failed.append(res)
            else:
                rnd.episodes.append(res)
    if not keep:
        shutil.rmtree(folder, ignore_errors=True)
    return rnd


def summary(rnd: Round) -> dict[str, float]:
    """Means over all decisions of a round, for the training log"""
    def cat(key: str) -> np.ndarray:
        parts = [c[key] for e in rnd.episodes for c in e.comps]
        return np.concatenate(parts) if parts else np.zeros(0)
    rew = [r for e in rnd.episodes for r in e.rewards]
    r = np.concatenate(rew) if rew else np.zeros(0)
    acts = np.concatenate([t.act for e in rnd.episodes for t in e.trajs]) if rnd.episodes else np.zeros(0)
    ep_ret = [float(sum(x.sum() for x in e.rewards)) / max(1, len(e.trajs)) for e in rnd.episodes]
    out = {
        "episodes": len(rnd.episodes), "failed": len(rnd.failed), "steps": int(len(r)),
        "reward": float(r.mean()) if len(r) else float("nan"),
        "episode_return": float(np.mean(ep_ret)) if ep_ret else float("nan"),
        "throughput": float(cat("thr").mean()) if len(r) else float("nan"),
        "latency": float(cat("lat").mean()) if len(r) else float("nan"),
        "ecn": float(cat("ecn").mean()) if len(r) else float("nan"),
        "nak": float(cat("nak").mean()) if len(r) else float("nan"),
        "scenario_episodes": sum(isinstance(e.spec, rl_env.ScenarioSpec) for e in rnd.episodes),
        "action_mean": float(acts.mean()) if len(acts) else float("nan"),
        "action_std": float(acts.std()) if len(acts) else float("nan"),
    }
    return out


def write_failures(path: Path, rnd: Round) -> None:
    if rnd.failed:
        with open(path, "a") as fh:
            fh.write(json.dumps(rnd.failed) + "\n")
