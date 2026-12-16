"""ccml rl-export <module>: the trained float policy distilled into the module's quantized actor.

The policy's mean (clamped to the module's action range, i.e. the action the module applies) is the target; the
inputs are the states of the run's last rollouts (obs_buffer.npy), i.e. the states the policy itself visits. The
actor (network.build_model(), Brevitas, quantization-aware) learns it by regression, then is saved where
`ccml convert` reads it:

    out/<module>/train/model.pt, convert_inputs.npy (states for the bit-exact checks), metrics.json

Next: ccml rl-qat <module> (quantization-aware fine-tuning, recommended), or directly ccml convert <module>,
ccml check-model, ccml check-hls, ccml sim + ccml rl-eval --cc network (closed loop
with the firmware), ccml deploy.
"""
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cc_ml.module import Module
from cc_ml.rl.policy import read_mlp


# ------------------------------------------------------------------------------------------------------------------
# ccml rl-export
# ------------------------------------------------------------------------------------------------------------------
def run(module: Module, args: Any) -> None:
    """ccml rl-export <module>: distills a run's float policy into the module's quantized actor.

    The actor (network.build_model(), Brevitas, quantization-aware) is trained by regression to output the policy's
    mean, clamped to the module's action range, on the states of the run's observation buffer (the newest states
    its rollouts visited; duplicates removed, 10 % held out for validation). Adam with a cosine learning-rate
    schedule, batches of 1024. Progress: training MSE and the validation error in log2 units (one action step of
    the hardware is 2^-10).

    Results go to out/<module>/train/, exactly what ccml convert reads after supervised training: model.pt (the
    actor in export form), convert_inputs.npy (up to 20000 validation states) and metrics.json (source: the policy
    file, stage "rl-export", validation errors). Next step: ccml rl-qat (fine-tuning) or ccml convert.

    Args:
        module: the module.
        args: the parsed command line of ccml rl-export: run (default "main"), policy (another policy file),
            epochs, lr.

    Raises:
        SystemExit: if the policy file or the run's obs_buffer.npy (written at its first checkpoint) is missing.
    """
    folder = module.out / "rl" / (args.run or "main")
    policy_file = args.policy or folder / "policy.mlp"
    if not policy_file.is_file():
        raise SystemExit(f"{policy_file} missing (ccml rl {module.name})")
    buf = folder / "obs_buffer.npy"
    if not buf.is_file():
        raise SystemExit(f"{buf} missing: the run has no checkpoint yet")
    policy = read_mlp(policy_file)
    policy.eval()
    x = np.load(buf).astype(np.float32)
    x = np.unique(x, axis=0)
    rng = np.random.default_rng(0)
    rng.shuffle(x)
    n_val = max(1, len(x) // 10)
    x_val, x_tr = torch.from_numpy(x[:n_val]), torch.from_numpy(x[n_val:])
    with torch.no_grad():
        y_tr = policy(x_tr).clamp(module.action_min, module.action_max)
        y_val = policy(x_val).clamp(module.action_min, module.action_max)

    net = module.load_py("network")
    actor = net.build_model()
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    bs = 1024
    print(f"distilling {policy_file} into the actor of {module.name}: {len(x_tr)} states (+{n_val} validation), "
          f"{args.epochs} epochs")
    for ep in range(args.epochs):
        actor.train()
        perm = torch.randperm(len(x_tr))
        tot = 0.0
        for s in range(0, len(x_tr), bs):
            i = perm[s:s + bs]
            loss = ((actor(x_tr[i]).squeeze(-1) - y_tr[i]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(i)
        sched.step()
        if ep % max(1, args.epochs // 10) == 0 or ep == args.epochs - 1:
            actor.eval()
            with torch.no_grad():
                err = (actor(x_val).squeeze(-1) - y_val).abs()
            print(f"  epoch {ep:3d}  train mse {tot / len(x_tr):.3e}  val mae {err.mean():.4f}  max {err.max():.4f}")
    actor.eval()
    with torch.no_grad():
        err = (actor(x_val).squeeze(-1) - y_val).abs()
    out = module.out / "train"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.to_export(actor).state_dict(), out / "model.pt")
    np.save(out / "convert_inputs.npy", x_val.numpy()[:20000])
    metrics = {"source": str(Path(policy_file).resolve()), "stage": "rl-export", "states": len(x),
               "val_mae": float(err.mean()),
               "val_max_abs": float(err.max()), "val_p99_abs": float(np.percentile(err.numpy(), 99)),
               "action_step": 2**-10}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"saved {out / 'model.pt'} (val mae {metrics['val_mae']:.4f}, p99 {metrics['val_p99_abs']:.4f} in "
          f"log2 units); next: ccml convert {module.name}")
