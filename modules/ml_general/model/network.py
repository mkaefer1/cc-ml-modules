"""Network of ml_general (Brevitas, quantization-aware). PLACEHOLDER: replace with the real model.

Brevitas layers replace torch.nn layers and simulate fixed-point arithmetic during training
(quantization-aware training). The "FixedPoint" quantizers restrict every scale factor to a
power of two, so each tensor is an ap_fixed<W,I> number in hardware and hls4ml can reproduce
the arithmetic exactly.

Contract with the rest of the module (keep it when replacing the network):
- build_model() returns the network; train.py and convert.py only use this function.
- Input: the N_FEATURES features as float, quantized by input_quant() to ap_fixed<16,1> with a constant
  scale. The feature preprocessor (features/features.hpp) produces exactly this format.
- Output: one value y = log2(rate factor), quantized by output_quant() to ap_fixed<12,2> with a constant
  scale, the action type of model/model.hpp (mlGeneralLog2Factor_t).
- Only layers hls4ml can convert through QONNX (QuantLinear, QuantReLU, QuantIdentity, ...).
"""

import torch
import torch.nn as nn
import brevitas.nn as qnn
from brevitas.inject.enum import ScalingImplType
from brevitas.quant import (
    Int8ActPerTensorFixedPoint,
    Int8WeightPerTensorFixedPoint,
    Int16Bias,
    Uint8ActPerTensorFixedPoint,
)

N_FEATURES: int = 8          # features/features.hpp: ML_GENERAL_N_FEATURES
INPUT_BITS: int = 16         # ap_fixed<16,1>: range [-1, 1), step 2^-15
OUTPUT_BITS: int = 12        # ap_fixed<12,2>: range [-2, 2), step 2^-10
WEIGHT_BITS: int = 8
ACT_BITS: int = 8


def input_quant() -> qnn.QuantIdentity:
    """ap_fixed<16,1>: constant scale 2^-15 (not learned, so it always matches the feature format)."""
    return qnn.QuantIdentity(
        act_quant=Int8ActPerTensorFixedPoint,
        bit_width=INPUT_BITS,
        scaling_impl_type=ScalingImplType.CONST,
        scaling_init=1.0,
        return_quant_tensor=True,
    )


def output_quant() -> qnn.QuantIdentity:
    """ap_fixed<12,2>: constant scale 2^-10, range [-2, 2)."""
    return qnn.QuantIdentity(
        act_quant=Int8ActPerTensorFixedPoint,
        bit_width=OUTPUT_BITS,
        scaling_impl_type=ScalingImplType.CONST,
        scaling_init=2.0,
        return_quant_tensor=False,
    )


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
    """Placeholder: a small MLP, only to exercise the pipeline (training, conversion, module)."""

    def __init__(self, n_features: int = N_FEATURES, hidden: tuple[int, ...] = (32, 16)) -> None:
        super().__init__()

        # Input quantization: the feature format
        self.inp: qnn.QuantIdentity = input_quant()

        # Neural network
        layers: list[nn.Module] = []
        n: int = n_features
        for h in hidden:
            layers += [qlinear(n_in=n, n_out=h), qrelu()]
            n = h
        self.body: nn.Sequential = nn.Sequential(*layers)
        self.out: qnn.QuantLinear = qlinear(n_in=n, n_out=1)

        # Output quantization: the action format
        self.out_q: qnn.QuantIdentity = output_quant()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_q(self.out(self.body(self.inp(x))))


def build_model() -> nn.Module:
    return CcMlp()
