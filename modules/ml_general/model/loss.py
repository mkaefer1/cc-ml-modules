"""Loss of ml_general. PLACEHOLDER: replace with the real (e.g. custom, asymmetric) loss.

train.py calls loss_fn(pred, target, x, weight) for every batch:
    pred    (batch, 1) model output y = log2(rate factor)
    target  (batch, 1) label: log2(expert rate at the next inference point / expert rate now)
    x       (batch, N_FEATURES) the model inputs, e.g. to weight rows by ECN or RTT state
            (names and order: dataset.json "features", features/features.hpp)
    weight  (batch, 1) per-row weight from the sampling settings (cut_weight in train.toml)
It returns a scalar tensor.
"""

import torch


def loss_fn(pred: torch.Tensor, target: torch.Tensor, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Weighted mean squared error."""
    del x  # unused by the placeholder
    return (weight * (pred - target) ** 2).sum() / weight.sum()
