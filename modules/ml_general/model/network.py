"""Quantized MLP in Brevitas.

Brevitas layers replace torch.nn layers and simulate fixed-point arithmetic during training
(quantization-aware training). The "FixedPoint" quantizers restrict every scale factor to a
power of two, so each tensor is an ap_fixed<W,I> number in hardware and hls4ml can reproduce
the arithmetic exactly.
"""

import torch
import torch.nn as nn
import brevitas.nn as qnn
from brevitas.quant import (
    Int8ActPerTensorFixedPoint,
    Int8WeightPerTensorFixedPoint,
    Int16Bias,
    Uint8ActPerTensorFixedPoint,
)

WEIGHT_BITS: int = 8
ACT_BITS: int = 8


def qlinear(n_in: int, n_out: int) -> qnn.QuantLinear:
    return qnn.QuantLinear(
        in_features=n_in,
        out_features=n_out,
        bias=True,
        weight_quant=Int8WeightPerTensorFixedPoint,
        weight_bit_width=WEIGHT_BITS,
        bias_quant=Int16Bias,
        return_quant_tensor=True,
    )


def qrelu() -> qnn.QuantReLU:
    return qnn.QuantReLU(
        act_quant=Uint8ActPerTensorFixedPoint,
        bit_width=ACT_BITS,
        return_quant_tensor=True,
    )


class CcMlp(nn.Module):
    def __init__(self, n_features: int = 4, hidden: tuple[int, ...] = (32, 32)) -> None:
        super().__init__()

        # Input quantization
        self.inp: qnn.QuantIdentity = qnn.QuantIdentity(
            act_quant=Int8ActPerTensorFixedPoint,
            bit_width=ACT_BITS,
            return_quant_tensor=True,
        )

        # Neural network
        layers: list[nn.Module] = []
        n: int = n_features
        for h in hidden:
            layers += [qlinear(n_in=n, n_out=h), qrelu()]
            n = h
        self.body: nn.Sequential = nn.Sequential(*layers)
        self.out: qnn.QuantLinear = qlinear(n_in=n, n_out=1)

        # Output quantization
        self.out_q: qnn.QuantIdentity = qnn.QuantIdentity(
            act_quant=Int8ActPerTensorFixedPoint,
            bit_width=ACT_BITS,
            return_quant_tensor=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_q(self.out(self.body(self.inp(x))))
