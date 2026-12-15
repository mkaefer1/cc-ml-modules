"""The reward of a decision: computed from the statistics of the interval that followed it (transitions.py) and
the episode's link (link.json). Weights from rl.toml [reward]:

    r = throughput x thr - latency x lat - loss x nak - ecn x ecn - fairness x |thr - 1/n|

    thr  acked bytes per time / capacity. Capacity: the bottleneck rate, or what the window allows if that is
         less (window / base RTT): a policy is never punished for a limit it cannot change
    lat  mean RTT of the interval / base RTT - 1 (0 without queueing), at most latency_cap. Intervals without an
         RTT sample keep the trajectory's previous RTT
    nak  NAKs / (ACKs + NAKs)            (loss; PFC keeps the fabric lossless, so normally 0)
    ecn  ACKs with ECN echo / ACKs
    n    flows sending at the decision (from the start gap of link.json)

Aurora (normalized): 10 x throughput - 1000 x latency - 2000 x loss, with throughput in packets/s and latency in
s. Divided by the throughput weight and with both terms normalized by the link, this is about
throughput - 0.18 x latency - 0.67 x loss (see wiki/rl-aurora-comparison.md). With PFC capping the queue that
latency weight was too weak; rl_general uses 1.0 (wiki/rl-training.md).
"""
from typing import Any

import numpy as np

from cc_ml.rl.transitions import Trajectory


def capacity_bps(link: dict[str, Any]) -> float:
    window_bps = link["window_bytes"] * 8e9 / link["base_rtt_ns"]
    return min(float(link["bottleneck_bps"]), window_bps)


def components(tr: Trajectory, link: dict[str, Any], cap: float) -> dict[str, np.ndarray]:
    s = tr.stats
    dt = np.maximum(s["dt_ns"].astype(np.float64), 1.0)
    thr = s["acked_bytes"] * 8e9 / dt / capacity_bps(link)
    base = float(link["base_rtt_ns"])
    rtt = np.empty(len(s))
    last = base
    for i in range(len(s)):
        if s["n_rtt"][i] > 0:
            last = s["rtt_sum_ns"][i] / s["n_rtt"][i]
        rtt[i] = last
    lat = np.clip(rtt / base - 1.0, 0.0, cap)
    n_resp = np.maximum(s["n_ack"] + s["n_nak"], 1)
    nak = s["n_nak"] / n_resp
    ecn = s["n_ecn"] / np.maximum(s["n_ack"], 1)
    senders = int(link.get("senders", 1))
    gap_ns = float(link.get("start_gap_us", 0.0)) * 1000
    if senders > 1 and gap_ns > 0:
        active = np.minimum(senders, np.floor(tr.t_ns / gap_ns) + 1)
    else:
        active = np.full(len(s), float(senders))
    return {"thr": thr, "lat": lat, "nak": nak, "ecn": ecn, "share": 1.0 / active, "rtt_ns": rtt}


def reward(tr: Trajectory, link: dict[str, Any], w: dict[str, Any]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    c = components(tr, link, float(w["latency_cap"]))
    r = (w["throughput"] * c["thr"] - w["latency"] * c["lat"] - w["loss"] * c["nak"] - w["ecn"] * c["ecn"]
         - w["fairness"] * np.abs(c["thr"] - c["share"]))
    return r.astype(np.float32), c
