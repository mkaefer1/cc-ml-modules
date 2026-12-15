"""Networks of rl_general.

The actor (Brevitas, quantization-aware) is what runs on the FPGA:

    input  8   feature set general_v1, ap_fixed<16,1> (quant.input_quant)
    dense  32  8-bit weights, 16-bit bias, quantized ReLU (8 bit)
    dense  16  8-bit weights, 16-bit bias, quantized ReLU (8 bit)
    dense  1   10-bit weights, 16-bit bias
    output 1   y = log2(rate factor), ap_fixed<12,2> (quant.output_quant): the action type of model.hpp

Smaller than ml_general's network (no input BatchNorm, two hidden layers): the actor is what runs on the FPGA, and
reinforcement learning evaluates it millions of times in ns-3. Without a BatchNorm the training form is already the
export form, so behaviour cloning and the quantized fine-tuning (ccml rl-qat) train exactly what is converted.

Training in three stages (wiki/rl-training.md):
1. Behaviour cloning (ccml train rl_general) trains the actor on DCQCN's decisions (quantization-aware).
2. PPO (ccml rl) trains float networks of the same shape (build_policy, build_critic: ReLU, not tanh as Aurora,
   because hls4ml computes tanh with a lookup table that the bit-exact checks cannot match); --init bc copies the
   cloned actor into the float policy. This stage is NOT quantization-aware: the policy's mean is a float MLP, its
   learned standard deviation only explores.
3. ccml rl-export distills the float mean into the actor (quantization-aware regression), and ccml rl-qat
   fine-tunes that actor with PPO, the quantized actor itself acting in ns-3 (quantization-aware RL). ccml convert
   turns the result into firmware.

Contract with the rest of the module (see cc_ml/module.py):
- build_model(): the network to train. to_export(model): the network to save and convert (here: model itself).
  build_export_model(): an empty network of the export form, to load the saved weights into.
- Input and output quantizers from cc_ml.train.quant, so the hls4ml ports are cc_ml::feature_t and
  cc_ml::log2_factor_t.
- RL (cc_ml/rl): build_policy(log_std) and build_critic(n_inputs), float; the policy's layers must match the
  actor's for --init bc.
"""
import torch
import torch.nn as nn

from cc_ml.rl.policy import Critic, GaussianPolicy
from cc_ml.train.quant import input_quant, output_quant, qlinear, qrelu

N_FEATURES: int = 8          # feature set general_v1
HIDDEN: tuple[int, ...] = (32, 16)
CRITIC_HIDDEN: tuple[int, ...] = (32, 16)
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


def build_policy(log_std: float) -> GaussianPolicy:
    return GaussianPolicy(N_FEATURES, HIDDEN, "relu", log_std)


def build_critic(n_inputs: int) -> Critic:
    return Critic(n_inputs, CRITIC_HIDDEN, "relu")
