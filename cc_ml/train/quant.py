"""Brevitas building blocks for module networks that hls4ml converts bit-exactly (through QONNX).

Brevitas layers replace torch.nn layers and simulate fixed-point arithmetic during training (quantization-aware
training). The "FixedPoint" quantizers restrict every scale factor to a power of two, so each tensor is an
ap_fixed<W,I> number in hardware and hls4ml can reproduce the arithmetic exactly.

Every network must start with input_quant() (the feature format) and end with output_quant() (the action format),
see cc_ml/contract.py; `ccml convert` checks both.
"""
import brevitas.nn as qnn
from brevitas.inject.enum import ScalingImplType
from brevitas.quant import (
    Int8ActPerTensorFixedPoint,
    Int8BiasPerTensorFixedPointInternalScaling,
    Int8WeightPerTensorFixedPoint,
    Uint8ActPerTensorFixedPoint,
)

from cc_ml.contract import ACTION_BITS, FEATURE_BITS


def input_quant() -> qnn.QuantIdentity:
    """ap_fixed<16,1>: constant scale 2^-15 (not learned, so it always matches the feature format)."""
    return qnn.QuantIdentity(
        act_quant=Int8ActPerTensorFixedPoint,
        bit_width=FEATURE_BITS,
        scaling_impl_type=ScalingImplType.CONST,
        scaling_init=1.0,
        return_quant_tensor=True,
    )


def output_quant() -> qnn.QuantIdentity:
    """ap_fixed<12,2>: constant scale 2^-10, range [-2, 2)."""
    return qnn.QuantIdentity(
        act_quant=Int8ActPerTensorFixedPoint,
        bit_width=ACTION_BITS,
        scaling_impl_type=ScalingImplType.CONST,
        scaling_init=2.0,
        return_quant_tensor=False,
    )


def qlinear(n_in: int, n_out: int, weight_bits: int, bias_bits: int) -> qnn.QuantLinear:
    """Fixed-point weights and a bias with its own power-of-two scale (independent of the input's scale, so the
    layer also works on float inputs, e.g. the output of an input BatchNorm during training)."""
    return qnn.QuantLinear(
        in_features=n_in,
        out_features=n_out,
        bias=True,
        weight_quant=Int8WeightPerTensorFixedPoint,
        weight_bit_width=weight_bits,
        bias_quant=Int8BiasPerTensorFixedPointInternalScaling,
        bias_bit_width=bias_bits,
        return_quant_tensor=False,
    )


def qrelu(bits: int) -> qnn.QuantReLU:
    """Unsigned fixed-point ReLU with a learned power-of-two scale."""
    return qnn.QuantReLU(
        act_quant=Uint8ActPerTensorFixedPoint,
        bit_width=bits,
        return_quant_tensor=True,
    )
