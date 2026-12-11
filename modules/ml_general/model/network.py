"""Network of ml_general (Brevitas, quantization-aware): Jolanda's architecture, adapted to the module.

Brevitas layers replace torch.nn layers and simulate fixed-point arithmetic during training
(quantization-aware training). The "FixedPoint" quantizers restrict every scale factor to a
power of two, so each tensor is an ap_fixed<W,I> number in hardware and hls4ml can reproduce
the arithmetic exactly.

Architecture (Jolanda's "finalized quantization aware neural network", QKeras):

    layer          shape   quantization (Jolanda: total, integer bits)   here (Brevitas)
    input          8       unquantized integers                           ap_fixed<16,1> (constant scale)
    input_bn       8       folded into dense_0                            BatchNorm1d, folded after training
    dense_0        128     kernel (10, 2), bias (32, 24)                  10-bit weights, 32-bit bias
    act_0          128     quantized ReLU (10, 7)                         10-bit unsigned
    dense_1        64      kernel (10, 2), bias (10, 2)                   10-bit weights, 10-bit bias
    act_1          64      quantized ReLU (10, 7)                         10-bit unsigned
    dense_2        32      kernel (10, 2), bias (10, 2)                   10-bit weights, 10-bit bias
    act_2          32      quantized ReLU (10, 7)                         10-bit unsigned
    output_dense   1       kernel (12, 8), bias (12, 8)                   12-bit weights, 12-bit bias
    output_relu    1       unquantized ReLU                               none: output quantized to ap_fixed<12,2>

Differences, forced by the module's contract:
- 8 inputs (the module's features, already scaled into [-1, 1)) instead of her 10 raw integer features.
- Output y = log2(rate factor), negative for cuts, instead of an absolute rate >= 0: no output ReLU.
- Bit widths as in her table; the integer bits are not fixed but chosen by Brevitas per tensor (power-of-two
  scale from the value range), because her integer bits were sized for raw integer inputs (e.g. RTT in ns).
  Per-tensor scales instead of QKeras' per-channel "alpha".

Input BatchNorm: trained as a float BatchNorm1d on the quantized inputs, then folded into dense_0
(to_export(): W' = W * a, b' = b + W c with a = gamma / sqrt(var + eps), c = beta - mean * a). The folded network
(build_export_model()) is what is fine-tuned briefly, saved, converted and runs on the FPGA.

Contract with the rest of the module (keep it when replacing the network):
- build_model(): the network to train. to_export(model): the network to save and convert (may equal model).
  build_export_model(): an empty network of the export form, to load the saved weights into.
- Input: the N_FEATURES features as float, quantized by input_quant() to ap_fixed<16,1> with a constant
  scale. The feature preprocessor (features/features.hpp) produces exactly this format.
- Output: one value y = log2(rate factor), quantized by output_quant() to ap_fixed<12,2> with a constant
  scale, the action type of model/model.hpp (mlGeneralLog2Factor_t).
- Only layers hls4ml can convert through QONNX (QuantLinear, QuantReLU, QuantIdentity, ...) in the export form.
"""

import copy

import torch
import torch.nn as nn
import brevitas.nn as qnn
from brevitas.inject.enum import ScalingImplType
from brevitas.quant import (
    Int8ActPerTensorFixedPoint,
    Int8BiasPerTensorFixedPointInternalScaling,
    Int8WeightPerTensorFixedPoint,
    Uint8ActPerTensorFixedPoint,
)

N_FEATURES: int = 8          # features/features.hpp: ML_GENERAL_N_FEATURES
INPUT_BITS: int = 16         # ap_fixed<16,1>: range [-1, 1), step 2^-15
OUTPUT_BITS: int = 12        # ap_fixed<12,2>: range [-2, 2), step 2^-10

HIDDEN: tuple[int, ...] = (128, 64, 32)
HIDDEN_WEIGHT_BITS: int = 10
HIDDEN_BIAS_BITS: tuple[int, ...] = (32, 10, 10)   # dense_0, dense_1, dense_2
ACT_BITS: int = 10
OUT_WEIGHT_BITS: int = 12
OUT_BIAS_BITS: int = 12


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


def qlinear(n_in: int, n_out: int, weight_bits: int, bias_bits: int) -> qnn.QuantLinear:
    """Fixed-point weights and a bias with its own power-of-two scale (independent of the input's scale, so the
    layer also works on the float output of the input BatchNorm during training)."""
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
    return qnn.QuantReLU(
        act_quant=Uint8ActPerTensorFixedPoint,
        bit_width=bits,
        return_quant_tensor=True,
    )


class CcNet(nn.Module):
    """Jolanda's architecture. With input_bn (training form), a BatchNorm1d normalizes the quantized inputs;
    the export form (input_bn=False) has it folded into dense_0."""

    def __init__(self, n_features: int = N_FEATURES, hidden: tuple[int, ...] = HIDDEN, input_bn: bool = True) -> None:
        super().__init__()

        # Input quantization: the feature format
        self.inp: qnn.QuantIdentity = input_quant()
        self.input_bn: nn.BatchNorm1d | None = nn.BatchNorm1d(n_features) if input_bn else None

        # dense_0 .. dense_2 with quantized ReLUs
        layers: list[nn.Module] = []
        n: int = n_features
        for h, bias_bits in zip(hidden, HIDDEN_BIAS_BITS):
            layers += [qlinear(n, h, HIDDEN_WEIGHT_BITS, bias_bits), qrelu(ACT_BITS)]
            n = h
        self.body: nn.Sequential = nn.Sequential(*layers)

        # output_dense, then the output quantization (the action format) instead of a ReLU
        self.out: qnn.QuantLinear = qlinear(n, 1, OUT_WEIGHT_BITS, OUT_BIAS_BITS)
        self.out_q: qnn.QuantIdentity = output_quant()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        if self.input_bn is not None:
            h = self.input_bn(h.value)
        return self.out_q(self.out(self.body(h)))


def build_model() -> nn.Module:
    """The network to train (with the input BatchNorm)."""
    return CcNet(input_bn=True)


def build_export_model() -> nn.Module:
    """The export form (input BatchNorm folded into dense_0), to load saved weights into."""
    return CcNet(input_bn=False)


def to_export(model: nn.Module) -> nn.Module:
    """Folds the input BatchNorm (eval statistics) into dense_0 and returns the export form. The weight and bias
    quantizers of dense_0 then quantize the folded values (scales follow from the new value range)."""
    assert isinstance(model, CcNet)
    if model.input_bn is None:
        return model
    export = build_export_model()
    state = {k: v for k, v in copy.deepcopy(model.state_dict()).items() if not k.startswith("input_bn.")}
    bn = model.input_bn
    assert bn.running_mean is not None and bn.running_var is not None
    with torch.no_grad():
        a = bn.weight / torch.sqrt(bn.running_var + bn.eps)        # per input feature
        c = bn.bias - bn.running_mean * a
        w = state["body.0.weight"]                                 # dense_0, (out, in)
        state["body.0.weight"] = w * a.unsqueeze(0)
        state["body.0.bias"] = state["body.0.bias"] + w @ c
    export.load_state_dict(state)
    return export
