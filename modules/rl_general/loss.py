"""Loss of rl_general for behaviour cloning (supervised pretraining of the actor on DCQCN's decisions).

`ccml train rl_general` builds the loss with build_loss(params) from the [loss] table of train.toml and calls it per
batch as loss(pred, target, x, weight, aux) (see modules/ml_general/loss.py for the arguments). Behaviour cloning
only needs a starting policy that behaves sensibly, so the loss is plain:

    name = "mse"     weighted mean squared error
    name = "huber"   weighted Huber loss with threshold delta (less pulled by the rare deep cuts)
"""
from collections.abc import Callable
from typing import Any

import torch

LossFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]

DEFAULTS: dict[str, Any] = {"name": "mse", "delta": 0.05}


def build_loss(params: dict[str, Any] | None) -> LossFn:
    p = {**DEFAULTS, **(params or {})}
    unknown = set(p) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown [loss] settings: {sorted(unknown)}")

    def mse(pred: torch.Tensor, target: torch.Tensor, x: torch.Tensor, weight: torch.Tensor,
            aux: torch.Tensor) -> torch.Tensor:
        del x, aux
        return (weight * (pred - target) ** 2).sum() / weight.sum()

    def huber(pred: torch.Tensor, target: torch.Tensor, x: torch.Tensor, weight: torch.Tensor,
              aux: torch.Tensor) -> torch.Tensor:
        del x, aux
        h = torch.nn.functional.huber_loss(pred, target, reduction="none", delta=float(p["delta"]))
        return (weight * h).sum() / weight.sum()

    if p["name"] == "mse":
        return mse
    if p["name"] == "huber":
        return huber
    raise ValueError(f"unknown loss '{p['name']}' (mse or huber)")
