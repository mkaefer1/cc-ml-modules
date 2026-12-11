"""Train the network of ml_general on the dataset (CPU is fine for a model this small).

    uv run python modules/ml_general/model/train.py                       # settings from model/train.toml
    uv run python modules/ml_general/model/train.py --config my.toml

Reads the dataset (modules/ml_general/dataset/build_dataset.py), splits it by run (train, val, held-out
scenarios, held-out link delays), trains build_model() from network.py with the loss from loss.py (build_loss
with the [loss] table of train.toml), turns it into
the export form (network.to_export(), e.g. folds the input BatchNorm) and fine-tunes that briefly if it changed,
evaluates every split (evaluate.py) and writes to out/ml_general/train/:
    model.pt              weights of the export form (convert.py reads them)
    metrics.json          final metrics per split, per scenario for the held-out scenarios
    history.json          loss and validation metrics per epoch
    plots/                training curves and result plots (plots.py)
    convert_inputs.npy    validation inputs for convert.py's bit-exact check
    train.toml            the configuration used
"""
import argparse
import json
import math
import shutil
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cc_ml_modules.paths import REPO, module_of_script, out_dir
from data import describe, load_info, load_splits
from evaluate import evaluate, predict, table
from loss import build_loss
from network import build_model, to_export
from plots import plot_all

HERE = Path(__file__).resolve().parent
OUT = out_dir(module_of_script(__file__)) / "train"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=HERE / "train.toml")
    args = parser.parse_args()
    cfg: dict[str, Any] = tomllib.loads(args.config.read_text())
    OUT.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg["seed"])
    splits = load_splits(REPO / cfg["dataset"], cfg["split"], cfg["sampling"]["max_rows_per_scenario"], cfg["seed"])
    print(describe(splits), flush=True)

    train = splits["train"]
    weight = torch.ones_like(train.y)
    weight[train.y < 0] = float(cfg["sampling"]["cut_weight"])
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train.x, train.y, weight, train.aux),
        batch_size=cfg["train"]["batch_size"], shuffle=True,
    )
    loss_fn = build_loss(cfg.get("loss"))
    tc = cfg["train"]

    history: list[dict[str, Any]] = []

    def make_optimizer(model: torch.nn.Module, lr: float, epochs: int) -> tuple[torch.optim.Optimizer, Any]:
        """Optimizer and a per-batch learning-rate schedule, from [train] in train.toml."""
        if tc.get("optimizer", "adam") == "adamw":
            opt: torch.optim.Optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                                           weight_decay=tc.get("weight_decay", 0.01))
        else:
            opt = torch.optim.Adam(model.parameters(), lr=lr)
        steps = max(1, epochs * len(loader))
        if tc.get("schedule", "step") == "cosine":
            warmup = int(tc.get("warmup_frac", 0.0) * steps)

            def factor(step: int) -> float:
                if step < warmup:
                    return (step + 1) / warmup
                progress = (step - warmup) / max(1, steps - warmup)
                return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        else:
            per_epoch = len(loader) * tc["lr_step_epochs"]

            def factor(step: int) -> float:
                return 0.5 ** (step // per_epoch)
        return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)

    def run_epochs(model: torch.nn.Module, epochs: int, lr: float, phase: str) -> None:
        opt, sched = make_optimizer(model, lr, epochs)
        clip = tc.get("grad_clip", 0.0)
        for _ in range(epochs):
            model.train()
            total, n = 0.0, 0
            for xb, yb, wb, ab in loader:
                opt.zero_grad()
                loss = loss_fn(model(xb), yb, xb, wb, ab)
                loss.backward()
                if clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
                sched.step()
                total += loss.item() * len(yb)
                n += len(yb)
            val = evaluate(model, splits["val"])
            epoch = len(history)
            history.append({"epoch": epoch, "phase": phase, "train_loss": total / n,
                            "lr": float(sched.get_last_lr()[0]),
                            **{f"val_{k}": v for k, v in val.items() if isinstance(v, float)}})
            print(f"epoch {epoch:3d} ({phase})  train loss {total / n:.6f}  val mae {val['mae']:.5f}  "
                  f"direction {val['direction_accuracy']:.3f}  cut recall {val['cut_recall']:.3f}", flush=True)

    model = build_model()
    run_epochs(model, tc["epochs"], tc["lr"], "train")

    # Export form (e.g. input BatchNorm folded into dense_0): what is converted and runs on the FPGA
    model.eval()
    export = to_export(model)
    if export is not model:
        before = evaluate(model, splits["val"])["mae"]
        after = evaluate(export, splits["val"])["mae"]
        print(f"export form: val mae {before:.5f} -> {after:.5f} after folding", flush=True)
        model = export
        if tc.get("export_finetune_epochs", 0) > 0:
            run_epochs(model, tc["export_finetune_epochs"], tc["export_finetune_lr"], "export fine-tune")
    model.eval()

    preds = {name: predict(model, s.x) for name, s in splits.items()}
    results = {name: evaluate(model, s, per_scenario=(name == "test_scenario"), pred=preds[name])
               for name, s in splits.items()}
    print("\n" + table(results))

    torch.save(model.state_dict(), OUT / "model.pt")
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    (OUT / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    dataset = REPO / cfg["dataset"]
    for path in plot_all(history, splits, preds, results, dataset, lambda x: predict(model, torch.from_numpy(x)),
                         load_info(dataset)["features"], OUT / "plots"):
        print(f"plot: {path}")
    rng = np.random.default_rng(cfg["seed"])
    val_x = splits["val"].x.numpy()
    np.save(OUT / "convert_inputs.npy", val_x[rng.choice(len(val_x), min(20000, len(val_x)), replace=False)])
    shutil.copy(args.config, OUT / "train.toml")
    print(f"\nsaved {OUT / 'model.pt'}, metrics.json, convert_inputs.npy")


if __name__ == "__main__":
    main()
