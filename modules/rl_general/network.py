"""Network of rl_general: the policy (actor), Brevitas, quantization-aware.

    input  8   feature set general_v1, ap_fixed<16,1> (quant.input_quant)
    dense  64  8-bit weights, 16-bit bias, quantized ReLU (8 bit)
    dense  32  8-bit weights, 16-bit bias, quantized ReLU (8 bit)
    dense  1   10-bit weights, 16-bit bias
    output 1   y = log2(rate factor), ap_fixed<12,2> (quant.output_quant): the action type of model.hpp

Smaller than ml_general's network (no input BatchNorm, two hidden layers): the actor is what runs on the FPGA, and
reinforcement learning evaluates it millions of times in ns-3. Without a BatchNorm the training form is already the
export form, so behaviour cloning and RL train exactly what is converted.

This network is the deterministic policy (the mean action). Training adds what only training needs outside of it:
for RL the exploration noise (a learned log standard deviation) and the critic, which are never converted.

Contract with the rest of the module (see cc_ml/module.py):
- build_model(): the network to train. to_export(model): the network to save and convert (here: model itself).
  build_export_model(): an empty network of the export form, to load the saved weights into.
- Input and output quantizers from cc_ml.train.quant, so the hls4ml ports are cc_ml::feature_t and
  cc_ml::log2_factor_t.
"""
import torch
import torch.nn as nn

from cc_ml.train.quant import input_quant, output_quant, qlinear, qrelu

N_FEATURES: int = 8          # feature set general_v1
HIDDEN: tuple[int, ...] = (64, 32)
WEIGHT_BITS: int = 8
BIAS_BITS: int = 16
ACT_BITS: int = 8
OUT_WEIGHT_BITS: int = 10
OUT_BIAS_BITS: int = 16


class Actor(nn.Module):
    def __init__(self, n_features: int = N_FEATURES, hidden: tuple[int, ...] = HIDDEN) -> None:
        super().__init__()
        self.inp = input_quant()
        layers: list[nn.Module] = []
        n = n_features
        for h in hidden:
            layers += [qlinear(n, h, WEIGHT_BITS, BIAS_BITS), qrelu(ACT_BITS)]
            n = h
        self.body = nn.Sequential(*layers)
        self.out = qlinear(n, 1, OUT_WEIGHT_BITS, OUT_BIAS_BITS)
        self.out_q = output_quant()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_q(self.out(self.body(self.inp(x))))


def build_model() -> nn.Module:
    return Actor()


def build_export_model() -> nn.Module:
    return Actor()


def to_export(model: nn.Module) -> nn.Module:
    return model
