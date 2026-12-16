"""A small fluid model of one flow on a bottleneck: tests the PPO loop without ns-3 (ccml rl --toy).

Not the module's feature set: the observations only resemble general_v1 (queue, RTT trend, ECN, rate), and the
dynamics are a queue fed at the sending rate. A policy that learns here says nothing about ns-3 or the FPGA; the
point is that PPO, the rewards and the logs work, in seconds.
"""
from typing import Any

import numpy as np
import torch

from cc_ml.rl import env as rl_env
from cc_ml.rl.policy import GaussianPolicy
from cc_ml.rl.reward import reward
from cc_ml.rl.rollout import Episode, Round, context_of
from cc_ml.rl.transitions import HEAD_DTYPE, Trajectory


# ------------------------------------------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------------------------------------------
# Decision interval of the toy model in ns (about general_v1's 16384 ns).
DT_NS = 16384.0


# ------------------------------------------------------------------------------------------------------------------
# A round on the toy model
# ------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def run_round(policy: GaussianPolicy, specs: list[rl_env.EpisodeSpec], decisions: int, a_min: float, a_max: float,
              wr: dict[str, Any], rng: np.random.Generator, sample: bool = True) -> Round:
    """Simulates a round on a fluid model of one flow per episode, instead of ns-3 (ccml rl --toy).

    Every episode is one flow on one bottleneck, all episodes stepped together as arrays. Per decision interval:
    the queue grows by (sending rate - capacity) x interval, ECN marks rise linearly between Kmin and Kmax, the RTT
    is the base RTT plus the queueing delay, and the sending rate is limited by the window. The features imitate
    general_v1's (queue, slow queue, RTT trend, ECN, ...) on its ap_fixed<16,1> grid, the actions are applied like
    the module's rate integrator (clamped to the action range, rate between 10 Mb/s and 100G). It is not a
    network simulation, but it reacts to the policy the way PPO needs, so it tests the training loop in seconds.

    Args:
        policy: the policy whose mean decides.
        specs: one single-link episode per flow (bottleneck, delay, ECN, window and start rate are used).
        decisions: decisions per episode.
        a_min, a_max: the module's action range.
        wr: the [reward] section.
        rng: random generator of the sampled actions.
        sample: sample actions around the mean (training); False: take the mean.

    Returns:
        A Round with one episode and one truncated trajectory per spec, rewarded like ns-3 episodes.
    """
    n = len(specs)
    cap = np.array([s.bottleneck_gbps * 1e9 for s in specs])
    base = np.array([4 * s.link_delay_us * 1000 + 2 * 4200 * 8 / (s.bottleneck_gbps) for s in specs])  # ns
    win = np.array([s.window_pkts * 4096.0 for s in specs])
    kmin = np.array([s.kmin_kb * 1024.0 for s in specs])
    kmax = np.array([s.kmax_kb * 1024.0 for s in specs])
    pmax = np.array([s.pmax for s in specs])
    rate = np.array([float(s.init_rate_mbps or 100000) * 1e6 for s in specs])
    q, q_slow, ecn_a = np.zeros(n), np.zeros(n), np.zeros(n)
    since_ecn, prev_rtt = np.ones(n) * 64, base.copy()
    obs_l, mu_l, y_l, rate_l, st_l, t_l = [], [], [], [], [], []
    obs = np.zeros((n, 8))
    log_std = policy.log_std.item()
    for t in range(decisions + 1):
        rtt = base + q * 8 / cap * 1e9
        x = np.stack([q / (2 * kmax), q_slow / (2 * kmax), (rtt - prev_rtt) / base, obs[:, 3], ecn_a,
                      np.minimum(since_ecn / 64, 1), np.full(n, 0.25), rate / 100e9], axis=1)
        x = _q(x).astype(np.float32)
        mu = policy(torch.from_numpy(x)).numpy()
        y = mu + (np.exp(log_std) * rng.standard_normal(n) if sample else 0)
        obs_l.append(x)
        mu_l.append(mu)
        y_l.append(y)
        rate_l.append(rate / 1e6)
        t_l.append(t * DT_NS)
        rate = np.clip(rate * 2 ** np.clip(y, a_min, a_max), 10e6, 100e9)
        send = np.minimum(rate, win * 8 / (rtt * 1e-9))
        q_new = np.clip(q + (send - cap) * DT_NS * 1e-9 / 8, 0, 4e6)
        delivered = np.where((q > 0) | (send >= cap), cap, send) * DT_NS * 1e-9 / 8
        p = np.where(q_new < kmin, 0, np.where(q_new > kmax, 1, pmax * (q_new - kmin) / np.maximum(kmax - kmin, 1)))
        pkts = np.maximum(delivered / 4096, 1)
        st = np.zeros(n, dtype=np.dtype(HEAD_DTYPE))
        st["dt_ns"] = int(DT_NS)
        st["acked_bytes"] = delivered.astype(np.uint64)
        st["n_ack"] = pkts.astype(np.uint32)
        st["n_ecn"] = (p * pkts).astype(np.uint32)
        st["n_rtt"] = pkts.astype(np.uint32)
        st["rtt_sum_ns"] = (base + (q + q_new) / 2 * 8 / cap * 1e9) * pkts
        st_l.append(st)
        obs[:, 3] = p
        ecn_a = ecn_a + (p - ecn_a) / 16
        since_ecn = np.where(p > 0, 0, since_ecn + 1)
        q_slow = q_slow + (q_new - q_slow) / 8
        prev_rtt = rtt
        q = q_new
    rnd = Round()
    for i, s in enumerate(specs):
        link = {"bottleneck_bps": cap[i], "base_rtt_ns": base[i], "window_bytes": win[i], "senders": 1}
        tr = Trajectory(key=i, obs=np.stack([o[i] for o in obs_l[:-1]]),
                        mu=np.array([m[i] for m in mu_l[:-1]], dtype=np.float32),
                        act=np.array([a[i] for a in y_l[:-1]], dtype=np.float32),
                        rate_mbps=np.array([r[i] for r in rate_l[:-1]]),
                        stats=np.array([st[i] for st in st_l[:-1]]), t_ns=np.array(t_l[:-1]),
                        last_obs=obs_l[-1][i], terminal=False)
        r, c = reward(tr, link, wr)
        rnd.episodes.append(Episode(s, link, [tr], [r], [c], context_of(link)))
    return rnd


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def _q(x: np.ndarray) -> np.ndarray:
    """Rounds features onto the ap_fixed<16,1> grid of the hardware: [-1, 1 - 2^-15] in steps of 2^-15."""
    return np.round(np.clip(x, -1.0, 1.0 - 2**-15) * 2**15) / 2**15
