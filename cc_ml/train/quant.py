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


# ------------------------------------------------------------------------------------------------------------------
# Quantizers of the network's ports
# ------------------------------------------------------------------------------------------------------------------
def input_quant() -> qnn.QuantIdentity:
    """The first layer of every network: quantizes its input to the feature format ap_fixed<16,1>.

    16 bits with the constant scale 2^-15: range [-1, 1), step 2^-15. The scale is not learned, so it always equals
    the format the feature sets produce; inputs already on that grid pass unchanged. Returns a QuantTensor, so the
    next layer knows the input's scale.

    Returns:
        The Brevitas QuantIdentity.
    """
    return qnn.QuantIdentity(
        act_quant=Int8ActPerTensorFixedPoint,
        bit_width=FEATURE_BITS,
        scaling_impl_type=ScalingImplType.CONST,
        scaling_init=1.0,
        return_quant_tensor=True,
    )


def output_quant() -> qnn.QuantIdentity:
    """The last layer of every network: quantizes its output to the action format ap_fixed<12,2>.

    12 bits with the constant scale 2^-10: range [-2, 2), step 2^-10, the type the module's model.hpp expects. Returns
    a plain tensor (the network's output).

    Returns:
        The Brevitas QuantIdentity.
    """
    return qnn.QuantIdentity(
        act_quant=Int8ActPerTensorFixedPoint,
        bit_width=ACTION_BITS,
        scaling_impl_type=ScalingImplType.CONST,
        scaling_init=2.0,
        return_quant_tensor=False,
    )


# ------------------------------------------------------------------------------------------------------------------
# Quantized layers
# ------------------------------------------------------------------------------------------------------------------
def qlinear(n_in: int, n_out: int, weight_bits: int, bias_bits: int) -> qnn.QuantLinear:
    """A fully connected layer with fixed-point weights and bias.

    Weights: weight_bits wide with a learned power-of-two scale. Bias: bias_bits wide with its own power-of-two scale,
    independent of the input's scale, so the layer also works on float inputs (e.g. an input BatchNorm's output
    during training, before it is folded into the layer).

    Args:
        n_in, n_out: number of inputs and outputs.
        weight_bits: bit width of the weights.
        bias_bits: bit width of the bias.

    Returns:
        The Brevitas QuantLinear, with a float tensor as output (the next quantizer rounds it).
    """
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
    """A ReLU whose output is quantized to an unsigned fixed-point number with a learned power-of-two scale.

    Args:
        bits: bit width of the output.

    Returns:
        The Brevitas QuantReLU, with a QuantTensor as output.
    """
    return qnn.QuantReLU(
        act_quant=Uint8ActPerTensorFixedPoint,
        bit_width=bits,
        return_quant_tensor=True,
    )
