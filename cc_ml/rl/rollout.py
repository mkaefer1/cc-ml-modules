"""One round of experience: episodes in parallel (ns-3 processes), read into trajectories with rewards."""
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
    spec: rl_env.EpisodeSpec
    link: dict[str, Any]
    trajs: list[Trajectory]
    rewards: list[np.ndarray]
    comps: list[dict[str, np.ndarray]]
    context: np.ndarray            # critic context of the episode: [bottleneck / 100G, base RTT / 20 us]


@dataclass
class Round:
    episodes: list[Episode] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)

    @property
    def steps(self) -> int:
        return sum(len(t.act) for e in self.episodes for t in e.trajs)


def context_of(link: dict[str, Any]) -> np.ndarray:
    return np.array([link["bottleneck_bps"] / 100e9, link["base_rtt_ns"] / 20000.0], dtype=np.float32)


def collect(out: Path, spec: rl_env.EpisodeSpec, ctrl: rl_env.Controller, wr: dict[str, Any],
            keep: bool) -> Episode | str:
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
    rewards, comps = [], []
    for t in trajs:
        r, c = reward(t, info, wr)
        rewards.append(r)
        comps.append(c)
    return Episode(spec, info, trajs, rewards, comps, context_of(info))


def run_round(folder: Path, specs: list[rl_env.EpisodeSpec], ctrl: rl_env.Controller, wr: dict[str, Any],
              jobs: int, keep: bool = False) -> Round:
    folder.mkdir(parents=True, exist_ok=True)
    jobs = jobs or os.cpu_count() or 1
    rnd = Round()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(collect, folder / f"ep_{i:04d}", s, ctrl, wr, keep) for i, s in enumerate(specs)]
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
        "action_mean": float(acts.mean()) if len(acts) else float("nan"),
        "action_std": float(acts.std()) if len(acts) else float("nan"),
    }
    return out


def write_failures(path: Path, rnd: Round) -> None:
    if rnd.failed:
        with open(path, "a") as fh:
            fh.write(json.dumps(rnd.failed) + "\n")
