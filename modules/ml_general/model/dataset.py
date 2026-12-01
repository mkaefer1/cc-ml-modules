"""Toy training data: a made-up "expert" congestion controller.

Stands in for the ns-3 logs. Each sample is what a CC module could compute from
ccEvents for one QP, and the label is the rate the expert would send at next.

Raw features (all relative, so they do not depend on the network's base RTT or line rate):
  0 rtt_ratio    RTT / base RTT          (>= 1, 1 = empty queues)
  1 rtt_trend    (RTT - previous RTT) / base RTT
  2 ecn_frac     fraction of the last 8 ACKs with ECN echo (0..1)
  3 rate_frac    current rate / line rate (0..1)
Label:
  next_rate_frac next rate / line rate (0..1)

Model inputs (to_model_inputs): the raw features scaled into [-1, 1) by powers of two, because
the input quantizer is one 8-bit fixed-point format shared by all features (range [-1, 1),
step 1/128). Unscaled, rtt_ratio (>= 1) would saturate and the model would never see the RTT.
The hardware feature stage applies the same scaling (shifts and clamps, no division).
"""
import numpy as np

FEATURES: list[str] = ["rtt_ratio", "rtt_trend", "ecn_frac", "rate_frac"]


def expert(x: np.ndarray) -> np.ndarray:
    rtt_ratio, rtt_trend, ecn_frac, rate = x.T
    congested = (ecn_frac > 0) | (rtt_ratio > 1.5)
    # multiplicative decrease, stronger with more ECN marks and a rising RTT
    dec = rate * (1.0 - 0.5 * ecn_frac - 0.2 * np.clip(rtt_trend, 0, 1))
    # additive increase when the path is clear
    inc = rate + 0.05
    return np.clip(np.where(congested, dec, inc), 0.01, 1.0)


def to_model_inputs(raw: np.ndarray) -> np.ndarray:
    rtt_ratio, rtt_trend, ecn_frac, rate = raw.T
    return np.stack([
        np.clip((rtt_ratio - 1.0) / 4.0, 0.0, 0.99),  # queueing delay, saturates at 5x base RTT
        np.clip(rtt_trend, -1.0, 0.99),
        np.clip(ecn_frac, 0.0, 0.99),
        rate,
    ], axis=1).astype(np.float32)


def make_dataset(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.stack([
        1.0 + rng.exponential(0.5, n),                  # rtt_ratio
        rng.normal(0.0, 0.2, n),                        # rtt_trend
        rng.integers(0, 9, n) / 8.0 * (rng.random(n) < 0.4),  # ecn_frac, 60% unmarked
        rng.uniform(0.01, 1.0, n),                      # rate_frac
    ], axis=1).astype(np.float32)
    return to_model_inputs(x), expert(x).astype(np.float32)[:, None]
