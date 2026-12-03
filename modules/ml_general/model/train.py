"""Train the network of ml_general on the dataset (CPU is fine for a model this small).

    uv run python modules/ml_general/model/train.py                       # settings from model/train.toml
    uv run python modules/ml_general/model/train.py --config my.toml

Reads the dataset (modules/ml_general/dataset/build_dataset.py), splits it by run (train, val, held-out
scenarios, held-out link delays), trains build_model() from network.py with loss_fn from loss.py, evaluates
every split (evaluate.py) and writes to out/ml_general/train/:
    model.pt              trained weights (convert.py reads them)
    metrics.json          final metrics per split, per scenario for the held-out scenarios
    history.json          loss and validation metrics per epoch
    plots/                training curves and result plots (plots.py)
    convert_inputs.npy    validation inputs for convert.py's bit-exact check
    train.toml            the configuration used
"""
import argparse
import json
import shutil
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cc_ml_modules.paths import REPO, module_of_script, out_dir
from data import describe, load_info, load_splits
from evaluate import evaluate, predict, table
from loss import loss_fn
from network import build_model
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
        torch.utils.data.TensorDataset(train.x, train.y, weight),
        batch_size=cfg["train"]["batch_size"], shuffle=True,
    )

    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg["train"]["lr_step_epochs"], gamma=0.5)
    history: list[dict[str, float]] = []
    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        total, n = 0.0, 0
        for xb, yb, wb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb, xb, wb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
        sched.step()
        val = evaluate(model, splits["val"])
        history.append({"epoch": epoch, "train_loss": total / n, "lr": float(sched.get_last_lr()[0]),
                        **{f"val_{k}": v for k, v in val.items() if isinstance(v, float)}})
        print(f"epoch {epoch:3d}  train loss {total / n:.6f}  val mae {val['mae']:.5f}  "
              f"direction {val['direction_accuracy']:.3f}  cut recall {val['cut_recall']:.3f}", flush=True)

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
