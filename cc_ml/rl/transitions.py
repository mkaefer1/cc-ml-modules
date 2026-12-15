"""The decision log of a run (decisions.bin, written by ns-3's cc-ml.cc) as trajectories.

Every record is one decision of a QP (kind 1), or the QP's last record (kind 2: the flow finished, kind 3: the
simulation ended). A record holds the decision (features x, policy mean mu, action y as sampled, before the
module's clamp, the rate before the decision) and the statistics of the interval that ended with it. So the
reward of decision i comes from the QP's record i+1.

A trajectory is one QP's decisions in order. Its last decision is dropped when the simulation ended in its
interval (the interval is cut short); the trajectory then ends "truncated" and PPO bootstraps from the value of
the last state. A flow that finished ends "terminal".
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REC_DECISION, REC_QP_DONE, REC_SIM_END = 1, 2, 3

HEAD_DTYPE = [
    ("key", "<u8"), ("flow", "<u8"), ("time_ns", "<i8"), ("dt_ns", "<i8"), ("kind", "<u4"), ("rate_mbps", "<u4"),
    ("mu", "<f4"), ("y", "<f4"), ("acked_bytes", "<u8"), ("n_ack", "<u4"), ("n_ecn", "<u4"), ("n_nak", "<u4"),
    ("n_rtt", "<u4"), ("n_cnp", "<u4"), ("pad", "<u4"), ("rtt_sum_ns", "<f8"), ("rtt_min_ns", "<u8"),
    ("rtt_max_ns", "<u8"),
]
HEAD_BYTES = 104


def read_log(path: Path) -> tuple[np.ndarray, dict]:
    """The records of decisions.bin and its description decisions.bin.json"""
    meta = json.loads(Path(str(path) + ".json").read_text())
    n = len(meta["features"])
    if meta["head_bytes"] != HEAD_BYTES:
        raise ValueError(f"{path}: record head of {meta['head_bytes']} bytes, expected {HEAD_BYTES}")
    pad = meta["record_bytes"] - HEAD_BYTES - 4 * n
    fields = HEAD_DTYPE + [("x", "<f4", (n,))]
    if pad:
        fields.append(("_pad", "V%d" % pad))
    dtype = np.dtype(fields)
    assert dtype.itemsize == meta["record_bytes"]
    return np.fromfile(path, dtype=dtype), meta


@dataclass
class Trajectory:
    key: int
    obs: np.ndarray          # [T, n_features] state at each decision
    mu: np.ndarray           # [T] policy mean (behaviour policy)
    act: np.ndarray          # [T] action taken (sampled, before the clamp)
    rate_mbps: np.ndarray    # [T] rate before the decision
    stats: np.ndarray        # [T] records with the statistics of each decision's interval (the next record)
    t_ns: np.ndarray         # [T] time of each decision
    last_obs: np.ndarray     # [n_features] state after the last decision (bootstrap), zeros when terminal
    terminal: bool


def trajectories(rec: np.ndarray) -> list[Trajectory]:
    out: list[Trajectory] = []
    for key in np.unique(rec["key"]):
        r = rec[rec["key"] == key]          # file order is time order per QP
        dec = np.flatnonzero(r["kind"] == REC_DECISION)
        if len(dec) < 2:
            continue
        # decision j is usable if a record follows it; its interval stats are in that record
        usable = dec[dec + 1 < len(r)]
        terminal = r["kind"][-1] == REC_QP_DONE
        if not terminal and len(usable) and r["kind"][usable[-1] + 1] == REC_SIM_END:
            usable = usable[:-1]             # interval cut by the end of the simulation
        if len(usable) == 0:
            continue
        nxt = r[usable + 1]
        if terminal:
            last_obs = np.zeros_like(r["x"][0])
        else:
            last_obs = nxt["x"][-1]          # a decision record (its state)
        out.append(Trajectory(
            key=int(key), obs=r["x"][usable], mu=r["mu"][usable], act=r["y"][usable],
            rate_mbps=r["rate_mbps"][usable], stats=nxt, t_ns=r["time_ns"][usable], last_obs=last_obs,
            terminal=bool(terminal and r["kind"][usable[-1] + 1] == REC_QP_DONE),
        ))
    return out
