"""The networks of PPO: a Gaussian policy and a critic, both float MLPs.

The policy's mean is the deterministic action y = log2(rate factor) that the module's quantized actor (network.py)
learns in the end (ccml rl-export); its standard deviation exp(log_std) is learned and only used for exploration.
The critic estimates the return of a state; it may get more inputs than the policy (an "asymmetric" critic: the
episode's link rate and base RTT, which the policy cannot see), it never runs on the FPGA.

ns-3 evaluates the policy itself (cc-ml.cc reads the MLP file written by write_mlp), so the environment only needs
the file, not Python, and rollouts run as plain ns-3 processes.

QuantPolicy is the quantization-aware variant (ccml rl-qat): its mean is the module's Brevitas actor, the network
that is converted to firmware. write_qmlp writes it with its fixed-point formats (MLP file version 2), and ns-3
computes exactly Brevitas' arithmetic: inputs, activations and output rounded (half to even) and saturated to their
power-of-two grids, weights and biases already on theirs.

MLP file (text):

    ccml_mlp <1|2>
    log_std <value>
    input_quant <scale> <min> <max>          version 2 only; scale 0: no quantization
    layers <L>
    <in> <out> <relu|tanh|linear>            version 1
    <in> <out> <act> <scale> <min> <max>     version 2: the layer's output quantizer (after the activation)
    <out rows of in weights>, <out biases>   per layer

A quantizer maps v to clamp(round(v / scale), min, max) * scale.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ACTIVATIONS: dict[str, type[nn.Module]] = {"relu": nn.ReLU, "tanh": nn.Tanh}


class Mlp(nn.Module):
    """Linear layers with an activation in between, linear output"""

    def __init__(self, n_in: int, hidden: tuple[int, ...], n_out: int, act: str = "relu") -> None:
        super().__init__()
        layers: list[nn.Module] = []
        n = n_in
        for h in hidden:
            layers += [nn.Linear(n, h), ACTIVATIONS[act]()]
            n = h
        layers.append(nn.Linear(n, n_out))
        self.net = nn.Sequential(*layers)
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def linears(self) -> list[nn.Linear]:
        return [m for m in self.net if isinstance(m, nn.Linear)]


class _Gaussian(nn.Module):
    """y ~ Normal(forward(x), exp(log_std)), one action"""
    log_std: nn.Parameter

    def dist(self, x: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self(x), self.log_std.exp().expand(x.shape[0]))


class GaussianPolicy(_Gaussian):
    """Float MLP mean"""

    def __init__(self, n_features: int, hidden: tuple[int, ...], act: str = "relu", log_std: float = -1.5) -> None:
        super().__init__()
        self.mean = Mlp(n_features, hidden, 1, act)
        self.log_std = nn.Parameter(torch.tensor(float(log_std)))
        # small initial actions: the first policy stays near "keep the rate"
        last = self.mean.linears()[-1]
        nn.init.uniform_(last.weight, -1e-3, 1e-3)
        nn.init.zeros_(last.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mean(x).squeeze(-1)


class QuantPolicy(_Gaussian):
    """The module's quantized actor (Brevitas) as the mean: what the FPGA runs"""

    def __init__(self, actor: nn.Module, log_std: float) -> None:
        super().__init__()
        self.actor = actor
        self.log_std = nn.Parameter(torch.tensor(float(log_std)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor(x).reshape(x.shape[0])


class Critic(nn.Module):
    def __init__(self, n_in: int, hidden: tuple[int, ...], act: str = "relu") -> None:
        super().__init__()
        self.v = Mlp(n_in, hidden, 1, act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.v(x).squeeze(-1)


def write_mlp(policy: GaussianPolicy, path: Path) -> None:
    """The policy in the text format of ns-3's cc-ml.cc (ccml_mlp 1). Written to a temporary file first, so a
    running simulation never reads half a file."""
    lines = ["ccml_mlp 1", f"log_std {policy.log_std.item():.9g}"]
    lin = policy.mean.linears()
    lines.append(f"layers {len(lin)}")
    for i, layer in enumerate(lin):
        act = policy.mean.act if i < len(lin) - 1 else "linear"
        lines.append(f"{layer.in_features} {layer.out_features} {act}")
        w = layer.weight.detach().double().cpu()
        b = layer.bias.detach().double().cpu()
        for row in w:
            lines.append(" ".join(f"{v:.9g}" for v in row.tolist()))
        lines.append(" ".join(f"{v:.9g}" for v in b.tolist()))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)


def _quant_spec(module: nn.Module) -> tuple[float, int, int]:
    """(scale, min, max) of a Brevitas activation quantizer (QuantIdentity, QuantReLU)"""
    q = module.act_quant
    scale = float(q.scale().item())
    bits = int(q.bit_width().item())
    if q.is_signed:
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        if q.is_narrow_range:
            lo += 1
    else:
        lo, hi = 0, (1 << bits) - 1
    return scale, lo, hi


@torch.no_grad()
def quant_layers(actor: nn.Module) -> tuple[tuple[float, int, int], list[dict]]:
    """The actor's layers with quantized weights and formats. Expects the structure of the module networks:
    QuantIdentity (input), then QuantLinear [QuantReLU] ..., then QuantIdentity (output)."""
    import brevitas.nn as qnn
    seq = [m for m in actor.modules() if isinstance(m, (qnn.QuantIdentity, qnn.QuantLinear, qnn.QuantReLU))]
    if len(seq) < 3 or not isinstance(seq[0], qnn.QuantIdentity) or not isinstance(seq[-1], qnn.QuantIdentity):
        raise SystemExit("actor: expected QuantIdentity, QuantLinear [QuantReLU] ..., QuantIdentity")
    layers: list[dict] = []
    for i, m in enumerate(seq[1:-1], start=1):
        if isinstance(m, qnn.QuantLinear):
            nxt = seq[i + 1]
            relu = isinstance(nxt, qnn.QuantReLU)
            if not relu and nxt is not seq[-1]:
                raise SystemExit("actor: a QuantLinear without activation must be the last layer")
            layers.append({
                "w": m.quant_weight().value.double().cpu().numpy(),
                "b": m.quant_bias().value.double().cpu().numpy(),
                "act": "relu" if relu else "linear",
                "q": _quant_spec(nxt if relu else seq[-1]),
            })
        elif not isinstance(m, qnn.QuantReLU) or not isinstance(seq[i - 1], qnn.QuantLinear):
            raise SystemExit(f"actor: unexpected {type(m).__name__}")
    return _quant_spec(seq[0]), layers


def write_qmlp(policy: QuantPolicy, path: Path) -> None:
    """The quantized policy in MLP file version 2 (see the module docstring)"""
    inp, layers = quant_layers(policy.actor)
    lines = ["ccml_mlp 2", f"log_std {policy.log_std.item():.9g}", f"input_quant {inp[0]:.17g} {inp[1]} {inp[2]}",
             f"layers {len(layers)}"]
    for layer in layers:
        out_n, in_n = layer["w"].shape
        q = layer["q"]
        lines.append(f"{in_n} {out_n} {layer['act']} {q[0]:.17g} {q[1]} {q[2]}")
        for row in layer["w"]:
            lines.append(" ".join(f"{v:.17g}" for v in row))
        lines.append(" ".join(f"{v:.17g}" for v in layer["b"]))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)


def mlp_file_forward(path: Path, x: np.ndarray) -> np.ndarray:
    """Reference of cc-ml.cc's forward pass (both versions) in float64, for tests"""
    tok = path.read_text().split()
    version = int(tok[1])
    pos = 4
    inp = None
    if version == 2:
        inp = (float(tok[pos + 1]), int(tok[pos + 2]), int(tok[pos + 3]))
        pos += 4
    n = int(tok[pos + 1])
    pos += 2

    def quant(v: np.ndarray, q: tuple[float, int, int]) -> np.ndarray:
        return np.clip(np.rint(v / q[0]), q[1], q[2]) * q[0] if q[0] > 0 else v

    a = x.astype(np.float64)
    if inp:
        a = quant(a, inp)
    for _ in range(n):
        n_in, n_out, act = int(tok[pos]), int(tok[pos + 1]), tok[pos + 2]
        pos += 3
        q = None
        if version == 2:
            q = (float(tok[pos]), int(tok[pos + 1]), int(tok[pos + 2]))
            pos += 3
        w = np.array(tok[pos:pos + n_in * n_out], dtype=np.float64).reshape(n_out, n_in)
        pos += n_in * n_out
        b = np.array(tok[pos:pos + n_out], dtype=np.float64)
        pos += n_out
        a = a @ w.T + b
        if act == "relu":
            a = np.maximum(a, 0)
        elif act == "tanh":
            a = np.tanh(a)
        if q:
            a = quant(a, q)
    return a[:, 0]


def read_mlp(path: Path) -> GaussianPolicy:
    """A policy from an MLP file (inverse of write_mlp)"""
    tok = path.read_text().split()
    assert tok[0] == "ccml_mlp" and tok[1] == "1", f"{path}: not a ccml_mlp 1 file (a float policy)"
    log_std = float(tok[3])
    n = int(tok[5])
    pos = 6
    shapes, params = [], []
    act = "relu"
    for i in range(n):
        n_in, n_out, a = int(tok[pos]), int(tok[pos + 1]), tok[pos + 2]
        pos += 3
        if i == 0:
            act = a if a != "linear" else "relu"
        w = torch.tensor([float(v) for v in tok[pos:pos + n_in * n_out]]).reshape(n_out, n_in)
        pos += n_in * n_out
        b = torch.tensor([float(v) for v in tok[pos:pos + n_out]])
        pos += n_out
        shapes.append((n_in, n_out))
        params.append((w, b))
    policy = GaussianPolicy(shapes[0][0], tuple(s[1] for s in shapes[:-1]), act, log_std)
    with torch.no_grad():
        for layer, (w, b) in zip(policy.mean.linears(), params):
            layer.weight.copy_(w)
            layer.bias.copy_(b)
    return policy


def copy_actor_into(policy: GaussianPolicy, actor: nn.Module) -> None:
    """Warm start: the weights of the module's actor (network.py, Brevitas, e.g. after behaviour cloning) into the
    policy's mean. Needs the same layer sizes. The actor's quantization (inputs, activations, output) is not
    copied: the float policy starts as a close approximation of it."""
    src = [m for m in actor.modules() if isinstance(m, nn.Linear)]   # brevitas QuantLinear is an nn.Linear
    dst = policy.mean.linears()
    if [(m.in_features, m.out_features) for m in src] != [(m.in_features, m.out_features) for m in dst]:
        raise SystemExit(f"actor layers {[(m.in_features, m.out_features) for m in src]} differ from the policy's "
                         f"{[(m.in_features, m.out_features) for m in dst]}: cannot warm-start from it")
    with torch.no_grad():
        for s, d in zip(src, dst):
            d.weight.copy_(s.weight.detach().float())
            d.bias.copy_(s.bias.detach().float())
