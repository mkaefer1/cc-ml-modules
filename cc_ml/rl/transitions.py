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


# ------------------------------------------------------------------------------------------------------------------
# Record format of decisions.bin
# ------------------------------------------------------------------------------------------------------------------
# Record kinds (field kind): a decision of a QP; the QP's last record because its flow finished; the QP's last
# record because the simulation ended.
REC_DECISION, REC_QP_DONE, REC_SIM_END = 1, 2, 3

# The fixed part of a record, as numpy dtype in file order: cc-ml.cc's RecordHead (packed, little endian). The
# features follow it as float32 x[n_features], then zero padding to a multiple of 8 bytes (see read_log).
#   key          the QP: (ns-3 node id << 32) | QP id, unique in a simulation
#   flow         ns-3's flow id of the QP
#   time_ns      time of the record; dt_ns: length of the interval it closes
#   kind         REC_DECISION, REC_QP_DONE or REC_SIM_END
#   rate_mbps    the QP's rate during the closed interval (= the rate before this record's decision)
#   mu, y        the policy's mean and the action taken (sampled, before the module's clamp)
#   acked_bytes, n_ack, n_ecn, n_nak, n_rtt, n_cnp
#                statistics of the closed interval: bytes acknowledged, ACKs, ACKs with ECN echo, NAKs, RTT
#                samples, CNPs
#   pad          alignment, always 0
#   rtt_sum_ns, rtt_min_ns, rtt_max_ns
#                sum, smallest and largest RTT sample of the closed interval
HEAD_DTYPE = [
    ("key", "<u8"), ("flow", "<u8"), ("time_ns", "<i8"), ("dt_ns", "<i8"), ("kind", "<u4"), ("rate_mbps", "<u4"),
    ("mu", "<f4"), ("y", "<f4"), ("acked_bytes", "<u8"), ("n_ack", "<u4"), ("n_ecn", "<u4"), ("n_nak", "<u4"),
    ("n_rtt", "<u4"), ("n_cnp", "<u4"), ("pad", "<u4"), ("rtt_sum_ns", "<f8"), ("rtt_min_ns", "<u8"),
    ("rtt_max_ns", "<u8"),
]

# Size of the fixed part in bytes. read_log checks it against decisions.bin.json, so a log written by a changed
# cc-ml.cc is noticed instead of misread.
HEAD_BYTES = 104


# ------------------------------------------------------------------------------------------------------------------
# Types
# ------------------------------------------------------------------------------------------------------------------
@dataclass
class Trajectory:
    """The decisions of one QP in one episode, in time order, each with the outcome of its interval.

    One entry per usable decision (see trajectories). obs, mu, act, rate_mbps and t_ns describe the decision itself;
    stats[i] is the record that closed decision i's interval, so reward.py computes decision i's reward from it.
    rollout.py may cut a trajectory into segments; a segment that does not end the trajectory is not terminal and
    has the next decision's state as last_obs.

    Attributes:
        key: the QP (see HEAD_DTYPE).
        obs: [T, n_features] the feature vector at each decision (the policy's input).
        mu: [T] the policy's mean at each decision (the behaviour policy PPO's ratio refers to).
        act: [T] the action taken: sampled around mu during training, before the module's clamp.
        rate_mbps: [T] the QP's rate before each decision.
        stats: [T] the record with the statistics of each decision's interval (fields of HEAD_DTYPE).
        t_ns: [T] time of each decision.
        last_obs: [n_features] the state after the last decision, for bootstrapping; zeros when terminal.
        terminal: the flow finished after the last decision (no future reward); False when the trajectory was cut
            by the end of the simulation or into segments.
    """
    key: int
    obs: np.ndarray          # [T, n_features] state at each decision
    mu: np.ndarray           # [T] policy mean (behaviour policy)
    act: np.ndarray          # [T] action taken (sampled, before the clamp)
    rate_mbps: np.ndarray    # [T] rate before the decision
    stats: np.ndarray        # [T] records with the statistics of each decision's interval (the next record)
    t_ns: np.ndarray         # [T] time of each decision
    last_obs: np.ndarray     # [n_features] state after the last decision (bootstrap), zeros when terminal
    terminal: bool


# ------------------------------------------------------------------------------------------------------------------
# Reading the log
# ------------------------------------------------------------------------------------------------------------------
def read_log(path: Path) -> tuple[np.ndarray, dict]:
    """Reads a decision log written by ns-3 (cc-ml.cc in CC mode 12 with --ccLog=true).

    decisions.bin is a flat array of fixed-size records. Its description decisions.bin.json gives the feature names,
    the size of the fixed part (head_bytes) and of a whole record (record_bytes). The numpy dtype is built from
    HEAD_DTYPE, the features and the padding, so the whole file is read in one call.

    Args:
        path: decisions.bin; decisions.bin.json must be next to it.

    Returns:
        (records, meta): a structured array with the fields of HEAD_DTYPE and x (the features), in file order; and
        the parsed decisions.bin.json.

    Raises:
        ValueError: if the fixed part's size differs from HEAD_BYTES (a log of another cc-ml.cc version).
        OSError: if a file cannot be read.
    """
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


def trajectories(rec: np.ndarray) -> list[Trajectory]:
    """Splits a decision log into one trajectory per QP, pairing each decision with the statistics of its interval.

    Per QP (key) the records are in time order. A decision's outcome, the statistics of the interval that followed
    it, is stored in the QP's next record, so a decision is usable only if a record follows it. The QP's last record
    decides how the trajectory ends:
      - REC_QP_DONE: the flow finished; the trajectory is terminal (nothing to bootstrap);
      - REC_SIM_END: the simulation stopped and cut the last decision's interval short, so that decision is
        dropped and the trajectory is truncated: PPO bootstraps from the value of last_obs, the state at the next
        (dropped) decision.
    QPs with fewer than two decisions give no trajectory.

    Args:
        rec: records as returned by read_log.

    Returns:
        The trajectories, ordered by key.
    """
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
