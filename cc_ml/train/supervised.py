"""ccml train: supervised training of a module's network on a dataset (CPU is fine for models this small).

    ccml train ml_general                       # settings from modules/ml_general/train.toml
    ccml train ml_general --config my.toml

Reads the dataset (ccml dataset), splits it by run (train, val, held-out scenarios, held-out link delays), clips the
labels to the module's action range, trains build_model() from the module's network.py with the loss from its
loss.py (build_loss with the [loss] table of train.toml), turns it into the export form (network.to_export(), e.g.
folds an input BatchNorm) and fine-tunes that briefly if it changed, evaluates every split (evaluate.py) and writes
to out/<module>/train/:
    model.pt              weights of the export form (ccml convert reads them)
    metrics.json          final metrics per split, per scenario for the held-out scenarios
    history.json          loss and validation metrics per epoch
    plots/                training curves and result plots (plots.py)
    convert_inputs.npy    validation inputs for the bit-exact checks of ccml convert and check-model
    train.toml            the configuration used
"""
import json
import math
import shutil
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cc_ml.module import Module
from cc_ml.paths import REPO
from cc_ml.train.data import describe, load_info, load_splits
from cc_ml.train.evaluate import evaluate, predict, table
from cc_ml.train.plots import plot_all


# ------------------------------------------------------------------------------------------------------------------
# ccml train
# ------------------------------------------------------------------------------------------------------------------
def run(module: Module, config: Path | None) -> None:
    """ccml train <module>: supervised training (behaviour cloning of DCQCN) of the module's network.

    Steps:
      1. configuration: modules/<module>/train.toml, or --config; the seed is set for torch and the sampling;
      2. data: the splits of the dataset (data.load_splits), labels clipped to the module's action range. Training
         batches carry (x, y, weight, aux); weight is [sampling].cut_weight on rows where the expert cut and 1
         elsewhere, so the rare cuts count more;
      3. training: network.build_model() for [train].epochs epochs with the loss of the module's loss.py
         (build_loss with the [loss] table; called as loss(output, y, x, weight, aux)), evaluated on the validation
         split after every epoch;
      4. export form: network.to_export(model), what is converted and runs on the FPGA (e.g. an input BatchNorm
         folded into the first layer). If it differs from the trained model, its validation error is printed and it
         is fine-tuned for [train].export_finetune_epochs at export_finetune_lr;
      5. evaluation of every split (per scenario for the held-out scenarios), printed as a table;
      6. results in out/<module>/train/: model.pt, metrics.json, history.json, the plots, convert_inputs.npy (up to
         20000 validation inputs, for ccml convert and check-model) and a copy of the configuration.

    Args:
        module: the module (its network.py, loss.py, train.toml and action range).
        config: another training configuration; None: the module's train.toml.

    Raises:
        KeyError: if the configuration lacks a required key.
        ValueError: see data.load_splits.
    """
    config = config or module.dir / "train.toml"
    cfg: dict[str, Any] = tomllib.loads(config.read_text())
    network = module.load_py("network")
    build_loss = module.load_py("loss").build_loss
    out = module.out / "train"
    out.mkdir(parents=True, exist_ok=True)
    label_clip = (module.action_min, module.action_max)

    torch.manual_seed(cfg["seed"])
    splits = load_splits(REPO / cfg["dataset"], cfg["split"], cfg["sampling"]["max_rows_per_scenario"], cfg["seed"],
                         label_clip)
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
        """The optimizer and a per-batch learning-rate schedule, from [train] in train.toml.

        optimizer: "adam" (default) or "adamw" (with weight_decay, default 0.01). schedule: "step" (default; halves the
        rate every lr_step_epochs epochs) or "cosine" (linear warm-up over warmup_frac of the steps, then a cosine decay
        to 0).

        Args:
            model: the model whose parameters are trained.
            lr: the peak learning rate.
            epochs: the number of epochs the schedule spans.

        Returns:
            (optimizer, scheduler); the scheduler is stepped after every batch.
        """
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
        """Trains a model for a number of epochs, evaluating on the validation split after each.

        Gradients are clipped to [train].grad_clip if it is set. Every epoch appends a row to the history (epoch, phase,
        train loss, learning rate, the validation metrics) and prints a line.

        Args:
            model: the model; trained in place.
            epochs: number of epochs.
            lr: peak learning rate (see make_optimizer).
            phase: label of the epochs in the history ("train" or "export fine-tune"; the plots mark the change).
        """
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

    model = network.build_model()
    run_epochs(model, tc["epochs"], tc["lr"], "train")

    # Export form (e.g. input BatchNorm folded into dense_0): what is converted and runs on the FPGA
    model.eval()
    export = network.to_export(model)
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

    torch.save(model.state_dict(), out / "model.pt")
    (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    dataset = REPO / cfg["dataset"]
    for path in plot_all(history, splits, preds, results, dataset, lambda x: predict(model, torch.from_numpy(x)),
                         load_info(dataset)["features"], label_clip, out / "plots"):
        print(f"plot: {path}")
    rng = np.random.default_rng(cfg["seed"])
    val_x = splits["val"].x.numpy()
    np.save(out / "convert_inputs.npy", val_x[rng.choice(len(val_x), min(20000, len(val_x)), replace=False)])
    shutil.copy(config, out / "train.toml")
    print(f"\nsaved {out / 'model.pt'}, metrics.json, convert_inputs.npy")
