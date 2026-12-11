"""Loss of ml_general: Jolanda's custom asymmetric, state-dependent loss (and plain MSE for comparison).

train.py builds the loss once with build_loss(params) from the [loss] table of train.toml and calls it for every
batch as loss(pred, target, x, weight, aux):
    pred    (batch, 1) model output y = log2(rate factor)
    target  (batch, 1) label: log2(expert rate at the next inference point / expert rate now)
    x       (batch, N_FEATURES) the model inputs (names and order: dataset.json "features")
    weight  (batch, 1) per-row weight from the sampling settings (cut_weight in train.toml)
    aux     (batch, N_AUX) simulation metadata, never a model input (names and order: dataset.json "aux"):
            seniority, rtt_ratio, ecn_curr, ecn_sum8 (modules/ml_general/dataset/build_dataset.py)
It returns a scalar tensor.

Asymmetric loss (Jolanda, section 4.4.2). Mispredicting the rate costs differently depending on the network
state. With S = seniority (share of the flow's bytes acknowledged), R = RTT ratio (latest RTT / base RTT) and the
congestion flag C = (ecn_curr > 0 and ecn_sum8 > 2) or R > congested_rtt_ratio:

    over  = relu(pred - target)    the model raises the rate more (or cuts less) than the expert
    under = relu(target - pred)    the model raises less (or cuts more) than the expert

    loss = (pred - target)^2
         + C                                    * over^2  * congested_over       severe congestion
         + (R > brake_rtt_ratio and not C)      * over^2  * brake_over           early RTT buildup
         + (push_rtt_ratio < R <= brake and not C) * under^2 * push_under        standard pushing
         + (R <= push_rtt_ratio and not C)      * under^2 * clear_under          clear pipe
         + (R <= push_rtt_ratio and not C)      * under   * clear_linear         utilization bonus (linear)

    scaled per row by the flow-seniority weight 1 + (1 - S) * seniority_scale (newer flows count more)
    and the sampling weight, then averaged.

Jolanda's values are the defaults (train.toml [loss]). Her target was an absolute rate in Gbps; here it is the
log2 rate factor, whose errors are much smaller (about 0.01 instead of Gbps). The squared terms scale alike, but
the linear utilization bonus weighs far more relative to them at this scale: tune clear_linear if it dominates.
"""
from collections.abc import Callable
from typing import Any

import torch

LossFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]

# Order of the aux columns (dataset.json "aux")
AUX_SENIORITY, AUX_RTT_RATIO, AUX_ECN_CURR, AUX_ECN_SUM8 = range(4)

DEFAULTS: dict[str, Any] = {
    "name": "asymmetric",            # "asymmetric" or "mse"
    "ecn_sum_threshold": 2,          # C: ecn_sum8 > this (together with ecn_curr > 0)
    "congested_rtt_ratio": 1.38,     # C: or R > this
    "brake_rtt_ratio": 1.28,         # early RTT buildup: R > this (and not C)
    "push_rtt_ratio": 1.12,          # standard pushing: push < R <= brake; clear pipe: R <= push
    "congested_over": 50.0,
    "brake_over": 35.0,
    "push_under": 25.0,
    "clear_under": 30.0,
    "clear_linear": 20.0,
    "seniority_scale": 2.0,
}


def mse(pred: torch.Tensor, target: torch.Tensor, x: torch.Tensor, weight: torch.Tensor,
        aux: torch.Tensor) -> torch.Tensor:
    """Weighted mean squared error."""
    del x, aux
    return (weight * (pred - target) ** 2).sum() / weight.sum()


def regions(aux: torch.Tensor, p: dict[str, Any]) -> dict[str, torch.Tensor]:
    """The four network-state regions of the asymmetric loss, as boolean (batch, 1) masks."""
    r = aux[:, AUX_RTT_RATIO:AUX_RTT_RATIO + 1]
    ecn_curr = aux[:, AUX_ECN_CURR:AUX_ECN_CURR + 1]
    ecn_sum = aux[:, AUX_ECN_SUM8:AUX_ECN_SUM8 + 1]
    congested = ((ecn_curr > 0) & (ecn_sum > p["ecn_sum_threshold"])) | (r > p["congested_rtt_ratio"])
    return {
        "congested": congested,
        "brake": (r > p["brake_rtt_ratio"]) & ~congested,
        "push": (r > p["push_rtt_ratio"]) & (r <= p["brake_rtt_ratio"]) & ~congested,
        "clear": (r <= p["push_rtt_ratio"]) & ~congested,
    }


def build_loss(params: dict[str, Any] | None = None) -> LossFn:
    """The loss selected and parametrized by the [loss] table of train.toml (missing keys: DEFAULTS)."""
    p = {**DEFAULTS, **(params or {})}
    if p["name"] == "mse":
        return mse
    if p["name"] != "asymmetric":
        raise ValueError(f"unknown loss {p['name']!r} (asymmetric, mse)")

    def asymmetric(pred: torch.Tensor, target: torch.Tensor, x: torch.Tensor, weight: torch.Tensor,
                   aux: torch.Tensor) -> torch.Tensor:
        del x
        diff = pred - target
        over = torch.relu(diff)
        under = torch.relu(-diff)
        reg = {k: v.float() for k, v in regions(aux, p).items()}
        loss = diff ** 2
        loss = loss + reg["congested"] * over ** 2 * p["congested_over"]
        loss = loss + reg["brake"] * over ** 2 * p["brake_over"]
        loss = loss + reg["push"] * under ** 2 * p["push_under"]
        loss = loss + reg["clear"] * under ** 2 * p["clear_under"]
        loss = loss + reg["clear"] * under * p["clear_linear"]
        seniority_w = 1.0 + (1.0 - aux[:, AUX_SENIORITY:AUX_SENIORITY + 1]) * p["seniority_scale"]
        return (weight * seniority_w * loss).mean()

    return asymmetric
