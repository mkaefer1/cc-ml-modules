"""The reward of a decision: computed from the statistics of the interval that followed it (transitions.py) and
the episode's link. Weights from rl.toml [reward]; two kinds (reward.kind):

capacity (one known bottleneck, rdma_rl_link only):

    r = throughput x thr - latency x lat - loss x nak - ecn x ecn - fairness x |thr - 1/n|

    thr  acked bytes per time / capacity. Capacity: the bottleneck rate, or what the window allows if that is
         less (window / base RTT): a policy is never punished for a limit it cannot change
    n    flows sending at the decision (from the start gap of link.json)

utility (any scenario, no capacity needed; in the style of PCC Vivace / Copa):

    r = throughput x log2(max(thr, floor)) - latency x lat - loss x nak - ecn x ecn

    thr  acked bytes per time / line rate (100G). The logarithm makes the reward of a relative rate change the same
         on every link (10 % more throughput is worth +0.14, at 5G as at 100G), and flows that each maximize it
         share a bottleneck proportionally fair, so the fair share never has to be known

Both:

    lat  mean RTT of the interval / base RTT - 1 (0 without queueing), at most latency_cap. Intervals without an
         RTT sample keep the trajectory's previous RTT. Base RTT: the link's (rdma_rl_link), otherwise the QP's
         smallest RTT sample of the episode (what Copa and Vivace use)
    nak  NAKs / (ACKs + NAKs)            (loss; PFC keeps the fabric lossless, so normally 0)
    ecn  ACKs with ECN echo / ACKs

Aurora (normalized): 10 x throughput - 1000 x latency - 2000 x loss, with throughput in packets/s and latency in
s. Divided by the throughput weight and with both terms normalized by the link, this is about
throughput - 0.18 x latency - 0.67 x loss (see wiki/rl-aurora-comparison.md). With PFC capping the queue that
latency weight was too weak; rl_general uses 1.0 (wiki/rl-training.md).
"""
from typing import Any

import numpy as np

from cc_ml.rl.transitions import Trajectory


# ------------------------------------------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------------------------------------------
# Line rate of the hosts (100G): the utility reward measures throughput as a fraction of it.
LINE_RATE_BPS = 100e9


# ------------------------------------------------------------------------------------------------------------------
# Reward of a trajectory
# ------------------------------------------------------------------------------------------------------------------
def reward(tr: Trajectory, link: dict[str, Any], w: dict[str, Any]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Computes the reward of every decision of a trajectory.

    Combines the terms of components with the weights of [reward]. For kind utility:
        r = throughput x log2(max(thr, floor)) - latency x lat - loss x nak - ecn x ecn
    for kind capacity:
        r = throughput x thr - latency x lat - loss x nak - ecn x ecn - fairness x |thr - share|
    The module docstring explains the terms and the choice between the kinds.

    Args:
        tr: the trajectory; tr.stats holds each decision's interval statistics.
        link: what is known about the episode's network (env.run_episode's result): for rdma_rl_link
            bottleneck_bps, base_rtt_ns, window_bytes, senders and start_gap_us; for a scenario bottleneck_bps 0
            and base_rtt_ns None.
        w: the [reward] section.

    Returns:
        (r, c): the rewards, one float32 per decision; and the terms (see components), kept for the training log.

    Raises:
        SystemExit: see components.
    """
    c = components(tr, link, w)
    penalty = w["latency"] * c["lat"] + w["loss"] * c["nak"] + w["ecn"] * c["ecn"]
    if "utility" in c:
        r = w["throughput"] * c["utility"] - penalty
    else:
        r = w["throughput"] * c["thr"] - penalty - w["fairness"] * np.abs(c["thr"] - c["share"])
    return r.astype(np.float32), c


def components(tr: Trajectory, link: dict[str, Any], w: dict[str, Any]) -> dict[str, np.ndarray]:
    """The terms of the reward for every decision of a trajectory, from the statistics of its interval.

        thr      throughput of the interval: acked bytes / interval length, divided by the capacity (kind capacity,
                 see capacity_bps) or by the line rate (kind utility)
        lat      mean RTT of the interval / base RTT - 1, clipped to [0, latency_cap]. An interval without an RTT
                 sample repeats the previous RTT (at first the base RTT); 0 throughout if no base RTT is known
        nak      NAKs / (ACKs + NAKs): loss (PFC keeps the fabric lossless, so normally 0)
        ecn      ACKs with ECN echo / ACKs
        rtt_ns   the RTT that lat is computed from
        utility  log2(max(thr, floor)), kind utility only
        share    the fair share 1 / (flows sending), from senders and start gap, kind capacity only

    Args:
        tr: the trajectory.
        link: env.run_episode's result (see reward).
        w: the [reward] section.

    Returns:
        The terms by name, each an array with one value per decision.

    Raises:
        SystemExit: for kind capacity without a known bottleneck (a scenario), or for an unknown kind.
    """
    s = tr.stats
    kind = w.get("kind", "capacity")
    dt = np.maximum(s["dt_ns"].astype(np.float64), 1.0)
    bps = s["acked_bytes"] * 8e9 / dt
    if kind == "capacity":
        if not link.get("bottleneck_bps"):
            raise SystemExit("reward.kind = capacity needs a known bottleneck (rdma_rl_link only): use "
                             "reward.kind = utility with [scenarios]")
        thr = bps / capacity_bps(link)
    elif kind == "utility":
        thr = bps / LINE_RATE_BPS
    else:
        raise SystemExit(f"reward.kind = {kind}: expected capacity or utility")
    base = base_rtt_ns(tr, link)
    rtt = np.empty(len(s))
    last = base
    for i in range(len(s)):
        if s["n_rtt"][i] > 0:
            last = s["rtt_sum_ns"][i] / s["n_rtt"][i]
        rtt[i] = last
    lat = np.clip(rtt / base - 1.0, 0.0, float(w["latency_cap"])) if base > 0 else np.zeros(len(s))
    n_resp = np.maximum(s["n_ack"] + s["n_nak"], 1)
    nak = s["n_nak"] / n_resp
    ecn = s["n_ecn"] / np.maximum(s["n_ack"], 1)
    out = {"thr": thr, "lat": lat, "nak": nak, "ecn": ecn, "rtt_ns": rtt}
    if kind == "utility":
        out["utility"] = np.log2(np.maximum(thr, float(w["floor"])))
    else:
        senders = int(link.get("senders", 1))
        gap_ns = float(link.get("start_gap_us", 0.0)) * 1000
        if senders > 1 and gap_ns > 0:
            active = np.minimum(senders, np.floor(tr.t_ns / gap_ns) + 1)
        else:
            active = np.full(len(s), float(senders))
        out["share"] = 1.0 / active
    return out


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def capacity_bps(link: dict[str, Any]) -> float:
    """What one flow can deliver on the episode's link: the bottleneck rate, or less if its window limits it.

    The window allows window / base RTT: with Coyote's 64-packet window a flow cannot fill a link whose
    bandwidth-delay product is larger. The capacity reward divides by this, so the policy is never punished for a
    limit it cannot change.

    Args:
        link: link.json of rdma_rl_link (bottleneck_bps, window_bytes, base_rtt_ns).

    Returns:
        The capacity in bit/s.
    """
    window_bps = link["window_bytes"] * 8e9 / link["base_rtt_ns"]
    return min(float(link["bottleneck_bps"]), window_bps)


def base_rtt_ns(tr: Trajectory, link: dict[str, Any]) -> float:
    """The RTT without queueing that the latency term compares against.

    rdma_rl_link knows it (link.json). In an rdma_cc scenario it is unknown, so the QP's smallest RTT sample of the
    episode is used, as Copa and PCC Vivace do. A QP that never saw an empty queue gets a base that is too high,
    and so a latency penalty that is too small.

    Args:
        tr: the trajectory.
        link: env.run_episode's result.

    Returns:
        The base RTT in ns; 0 if it is unknown and the QP has no RTT sample (the latency term is then 0).
    """
    if link.get("base_rtt_ns"):
        return float(link["base_rtt_ns"])
    s = tr.stats
    has = s["n_rtt"] > 0
    return float(s["rtt_min_ns"][has].min()) if has.any() else 0.0
