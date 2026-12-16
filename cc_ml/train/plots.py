"""Plots of a supervised training run (PNG files).

Called by `ccml train` at the end of training; `ccml plots <module>` redraws the plots of the last run
(out/<module>/train/: model.pt, history.json, train.toml).

Plots (out/<module>/train/plots/):
    training_curves.png    train loss and validation metrics per epoch
    pred_vs_label.png      model output against the expert's label, per split (density)
    errors_by_decision.png error per kind of expert decision (cut / keep / raise), per split
    cut_depth.png          on the expert's cuts: how deep the expert and the model cut
    per_scenario.png       error and cut recall per scenario (validation and held-out scenarios)
    flow_example.png       one validation flow over time: expert rate, model's rate, label and output

Colors: the categorical order and surfaces of the dataviz reference palette (validated for color vision
deficiencies); every series also has a legend and the bars carry their values as labels.
"""
import json
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from cc_ml.train.data import Split, labels  # noqa: E402

if TYPE_CHECKING:
    from cc_ml.module import Module


# ------------------------------------------------------------------------------------------------------------------
# Palette and parameters
# ------------------------------------------------------------------------------------------------------------------
# Reference palette (light mode)
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # blue, orange, aqua, yellow (fixed order)
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#eaf2fc", "#2a78d6", "#0d3a78"])

# Length of the zoomed window in flow_example (ms).
ZOOM_MS = 2.0

# Display names of the splits.
SPLIT_LABELS = {"train": "train", "val": "validation", "test_scenario": "held-out scenarios",
                "test_delay": "held-out link delay"}

# The kinds of expert decision (metric suffix, display name), in plot order.
DECISIONS = [("down", "expert cut"), ("keep", "expert kept"), ("up", "expert raised")]


# ------------------------------------------------------------------------------------------------------------------
# ccml plots
# ------------------------------------------------------------------------------------------------------------------
def run(module: "Module") -> None:
    """ccml plots <module>: redraws the plots of the module's last supervised training run.

    Reloads what the run used: its saved configuration (out/<module>/train/train.toml), the dataset's splits, the
    weights model.pt and the history. Recomputes the predictions and metrics, then draws into
    out/<module>/train/plots/ (plot_all). Useful after changing a plot, without training again.

    Args:
        module: the module.

    Raises:
        FileNotFoundError: if the module has not been trained (no train.toml, model.pt or history.json).
    """
    import torch

    from cc_ml.paths import REPO
    from cc_ml.train.data import load_info, load_splits
    from cc_ml.train.evaluate import evaluate, predict

    train_dir = module.out / "train"
    cfg = tomllib.loads((train_dir / "train.toml").read_text())
    label_clip = (module.action_min, module.action_max)
    dataset = REPO / cfg["dataset"]
    splits = load_splits(dataset, cfg["split"], cfg["sampling"]["max_rows_per_scenario"], cfg["seed"], label_clip)
    model = module.load_py("network").build_export_model()
    model.load_state_dict(torch.load(train_dir / "model.pt"))
    preds = {name: predict(model, s.x) for name, s in splits.items()}
    results = {name: evaluate(model, s, pred=preds[name]) for name, s in splits.items()}
    history = json.loads((train_dir / "history.json").read_text())
    features = load_info(dataset)["features"]
    for path in plot_all(history, splits, preds, results, dataset,
                         lambda x: predict(model, torch.from_numpy(x)), features, label_clip, train_dir / "plots"):
        print(f"plot: {path}")


# ------------------------------------------------------------------------------------------------------------------
# All plots of a run
# ------------------------------------------------------------------------------------------------------------------
def plot_all(history: list[dict[str, Any]], splits: dict[str, Split], preds: dict[str, np.ndarray],
             results: dict[str, dict[str, Any]], dataset: Path, predict_fn: Callable[[np.ndarray], np.ndarray],
             features: list[str], label_clip: tuple[float, float], out: Path) -> list[Path]:
    """Draws every plot of a training run into a folder (see the module docstring for the list).

    The plots that need the validation split (all except training_curves and errors_by_decision) are skipped
    without it.

    Args:
        history: one row per epoch (from training).
        splits: the dataset's splits.
        preds: the model's outputs per split.
        results: the metrics per split (train.evaluate).
        dataset: the dataset folder (flow_example reads a whole flow from it).
        predict_fn: the model as a function of float32 features [n, n_features] -> outputs [n].
        features: the feature names (columns of the dataset).
        label_clip: the module's action range.
        out: the folder; created if missing.

    Returns:
        The written files.
    """
    _style()
    out.mkdir(parents=True, exist_ok=True)
    paths = [training_curves(history, out / "training_curves.png"),
             errors_by_decision(results, out / "errors_by_decision.png")]
    if "val" in splits:
        paths += [pred_vs_label(splits, preds, out / "pred_vs_label.png"),
                  cut_depth(splits, preds, out / "cut_depth.png"),
                  per_scenario(splits, preds, out / "per_scenario.png"),
                  flow_example(splits, dataset, predict_fn, features, label_clip, out / "flow_example.png")]
    return paths


# ------------------------------------------------------------------------------------------------------------------
# The plots
# ------------------------------------------------------------------------------------------------------------------
def training_curves(history: list[dict[str, Any]], path: Path) -> Path:
    """Four panels over the epochs: training loss, validation MAE, validation direction accuracy, and validation
    cut recall and precision. A dotted line marks the start of the export fine-tune, if there was one.

    Args:
        history: one row per epoch.
        path: the PNG file.

    Returns:
        path.
    """
    epochs = [h["epoch"] + 1 for h in history]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    panels = [
        (axes[0, 0], "Training loss", [("train_loss", "train loss", SERIES[0])], None),
        (axes[0, 1], "Validation: mean absolute error of y", [("val_mae", "MAE", SERIES[0])], None),
        (axes[1, 0], "Validation: direction accuracy", [("val_direction_accuracy", "same direction", SERIES[0])],
         (0, 1)),
        (axes[1, 1], "Validation: cuts", [("val_cut_recall", "recall (model cuts when expert does)", SERIES[0]),
                                          ("val_cut_precision", "precision (expert cut when model does)",
                                           SERIES[1])], (0, 1)),
    ]
    # First epoch of the export fine-tune (e.g. after folding the input BatchNorm), if there is one
    ft = next((h["epoch"] + 1 for h in history if h.get("phase", "train") != "train"), None)
    for ax, title, series, ylim in panels:
        for key, label, color in series:
            ax.plot(epochs, [h[key] for h in history], color=color, label=label, marker="o", markersize=4)
        if ft is not None:
            ax.axvline(ft - 0.5, color=MUTED, linewidth=1, linestyle=":")
            ax.annotate("export fine-tune", xy=(ft - 0.5, 1), xycoords=("data", "axes fraction"), xytext=(3, -10),
                        textcoords="offset points", fontsize=7, color=TEXT_SECONDARY)
        ax.set_title(title, loc="left")
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if ylim:
            ax.set_ylim(*ylim)
        if len(series) > 1:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=len(series))
    return _save(fig, path)


def pred_vs_label(splits: dict[str, Split], preds: dict[str, np.ndarray], path: Path) -> Path:
    """Density of the model's output against the expert's label (hexagonal bins, log color scale), one panel per
    evaluation split (validation and the held-out splits); points on the diagonal are perfect predictions.

    Args:
        splits: the splits.
        preds: the model's outputs per split.
        path: the PNG file.

    Returns:
        path.
    """
    names = [n for n in ("val", "test_scenario", "test_delay") if n in splits]
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.2), squeeze=False)
    lim = (-1.05, 0.3)
    for ax, name in zip(axes[0], names):
        y = splits[name].y.numpy().reshape(-1)
        hb = ax.hexbin(y, preds[name], gridsize=60, extent=(*lim, *lim), cmap=SEQUENTIAL, norm=LogNorm(),
                       mincnt=1, linewidths=0)
        ax.plot(lim, lim, color=MUTED, linewidth=1, linestyle="--", label="model = expert")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_title(SPLIT_LABELS[name], loc="left")
        ax.set_xlabel("expert label y")
        ax.set_ylabel("model output y")
        ax.legend(loc="upper left")
        fig.colorbar(hb, ax=ax, label="rows (log scale)")
    fig.suptitle("Model output against the expert's label (y = log2 rate factor)", x=0.01, ha="left",
                 color=TEXT)
    return _save(fig, path)


def errors_by_decision(results: dict[str, dict[str, Any]], path: Path) -> Path:
    """Bar chart of the mean absolute error per kind of expert decision (cut, keep, raise), one bar per split.

    Args:
        results: the metrics per split.
        path: the PNG file.

    Returns:
        path.
    """
    names = [n for n in ("train", "val", "test_scenario", "test_delay") if n in results]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.8 / len(names)
    x = np.arange(len(DECISIONS))
    for i, name in enumerate(names):
        vals = [results[name][f"mae_{d}"] for d, _ in DECISIONS]
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * width, vals, width, color=SERIES[i],
                      edgecolor=SURFACE, linewidth=2, label=SPLIT_LABELS[name])
        ax.bar_label(bars, fmt="%.3f", fontsize=7, color=TEXT_SECONDARY, padding=2)
    ax.set_xticks(x, [label for _, label in DECISIONS])
    ax.set_ylabel("mean absolute error of y")
    ax.set_title("Error per kind of expert decision", loc="left")
    ax.legend(ncol=len(names), loc="upper right")
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def cut_depth(splits: dict[str, Split], preds: dict[str, np.ndarray], path: Path) -> Path:
    """Histograms of y on the validation rows where the expert cut: the expert's label and the model's output. Shows
    whether the model cuts as deep as DCQCN (-1 = halve the rate).

    Args:
        splits: the splits (uses validation).
        preds: the model's outputs per split.
        path: the PNG file.

    Returns:
        path.
    """
    y = splits["val"].y.numpy().reshape(-1)
    down = y < 0
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(-1.0, 0.25, 51).tolist()
    ax.hist(y[down], bins=bins, histtype="step", color=SERIES[0], linewidth=2, label="expert (DCQCN)")
    ax.hist(preds["val"][down], bins=bins, histtype="step", color=SERIES[1], linewidth=2, label="model")
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("y on the rows where the expert cut (−1 = halve the rate, 0 = keep)")
    ax.set_ylabel("rows")
    ax.set_title(f"Cut depth, validation ({int(down.sum())} expert cuts)", loc="left")
    ax.legend(loc="upper center")
    return _save(fig, path)


def per_scenario(splits: dict[str, Split], preds: dict[str, np.ndarray], path: Path) -> Path:
    """Mean absolute error and cut recall per scenario, as horizontal bars sorted by error; validation scenarios and
    held-out scenarios in two colors.

    Args:
        splits: the splits (uses validation and held-out scenarios).
        preds: the model's outputs per split.
        path: the PNG file.

    Returns:
        path.
    """
    rows = []
    for name in ("val", "test_scenario"):
        if name not in splits:
            continue
        y = splits[name].y.numpy().reshape(-1)
        for scen, idx in splits[name].meta.groupby("scenario").indices.items():
            down = y[idx] < 0
            rows.append((f"{scen}" + (" (held out)" if name == "test_scenario" else ""),
                         float(np.mean(np.abs(preds[name][idx] - y[idx]))),
                         float(np.mean(preds[name][idx][down] < 0)) if down.any() else float("nan"),
                         SERIES[0] if name == "val" else SERIES[1]))
    rows.sort(key=lambda r: r[1])
    labels = [r[0] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.35 * len(rows) + 1.5), sharey=True)
    for ax, k, title, fmt in ((axes[0], 1, "Mean absolute error of y", "%.4f"),
                              (axes[1], 2, "Cut recall", "%.2f")):
        vals = [r[k] for r in rows]
        bars = ax.barh(labels, np.nan_to_num(vals), color=[r[3] for r in rows], edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, labels=[(fmt % v) if np.isfinite(v) else "no expert cuts" for v in vals],
                     fontsize=7, color=TEXT_SECONDARY, padding=2)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[1].set_xlim(0, 1.1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[0]), plt.Rectangle((0, 0), 1, 1, color=SERIES[1])]
    axes[1].legend(handles, ["validation (trained scenarios)", "held-out scenarios"], loc="lower right")
    return _save(fig, path)


def flow_example(splits: dict[str, Split], dataset: Path, predict_fn: Callable[[np.ndarray], np.ndarray],
                 features: list[str], label_clip: tuple[float, float], path: Path) -> Path:
    """One validation flow over time: the one with the most expert cuts among the sampled rows.

    All its inference points are read from the dataset (not only the sampled ones) and the model is run on them.
    Panels: the expert's rate over the whole flow (log scale); a zoom into the ZOOM_MS window with the most cuts,
    showing the expert's rate and where the model would step to (rate x 2^output); and in the same window the
    expert's labels and the model's outputs.

    Args:
        splits: the splits (uses validation).
        dataset: the dataset folder.
        predict_fn: the model as a function of features -> outputs.
        features: the feature names.
        label_clip: the module's action range.
        path: the PNG file.

    Returns:
        path.
    """
    meta = splits["val"].meta.assign(y=splits["val"].y.numpy().reshape(-1))
    cuts = meta[meta["y"] < 0].groupby(["run_id", "flow_num"]).size()
    run_id, flow = cuts.idxmax() if len(cuts) else meta.groupby(["run_id", "flow_num"]).size().idxmax()
    df = pd.read_parquet(dataset / f"{run_id}.parquet")
    f = df[df["flow_num"] == flow].sort_values("time_ns")
    pred = predict_fn(f[features].to_numpy(np.float32, copy=True))
    t_ms = (f["time_ns"] - f["time_ns"].min()) / 1e6
    rate = f["rate_bps"] / 1e9
    row = f.iloc[0]
    y = labels(f, label_clip)

    # Zoom: the 2 ms window with the most expert cuts
    cut_t = t_ms[y < 0].to_numpy()
    if len(cut_t):
        counts = [np.sum((cut_t >= c) & (cut_t < c + ZOOM_MS)) for c in cut_t]
        z0 = float(cut_t[int(np.argmax(counts))]) - 0.2
    else:
        z0 = float(t_ms.iloc[len(t_ms) // 2])
    z1 = z0 + ZOOM_MS
    zoom = ((t_ms >= z0) & (t_ms < z1)).to_numpy()
    tz = t_ms[zoom]

    fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(10, 8.5), gridspec_kw={"height_ratios": [1, 1.2, 1.2]})
    a0.plot(t_ms, rate, color=SERIES[0], linewidth=1, label="expert rate")
    a0.axvspan(z0, z1, color=GRID, alpha=0.9, label=f"zoom window ({ZOOM_MS:g} ms)")
    a0.set_yscale("log")
    a0.set_ylabel("rate (Gb/s)")
    a0.set_xlabel("time since the flow's first inference point (ms)")
    a0.set_title(f"Example validation flow: {row['scenario']}, link delay {row['linkDelay']}, ECN {row['kmin']}/"
                 f"{row['kmax']} KB, seed {row['run']} ({len(f)} inference points)", loc="left")
    a0.legend(loc="lower right")

    a1.step(tz, rate[zoom], where="post", color=SERIES[0], linewidth=1.5, label="expert rate now")
    a1.plot(tz, (rate * 2 ** pred)[zoom], color=SERIES[1], linewidth=0, marker="o", markersize=4,
            label="expert rate × 2^(model output): where the model would step to")
    a1.set_ylabel("rate (Gb/s)")
    a1.set_title("Zoom: rates (one point per inference point, every ~16 µs)", loc="left")
    a1.legend(loc="lower right")

    a2.axhline(0, color=MUTED, linewidth=1)
    a2.plot(tz, y[zoom], color=SERIES[0], linewidth=0, marker="o", markersize=4, label="expert label y")
    a2.plot(tz, pred[zoom], color=SERIES[1], linewidth=0, marker="o", markersize=4, label="model output y")
    a2.set_ylabel("y (log2 rate factor)")
    a2.set_xlabel("time since the flow's first inference point (ms)")
    a2.set_title("Zoom: decisions", loc="left")
    a2.legend(loc="lower right")
    return _save(fig, path)


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def _style() -> None:
    """Sets matplotlib's defaults for all plots: the palette's surfaces and text colors, light grid, no top and right
    spines, small fonts.
    """
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_SECONDARY, "axes.titlecolor": TEXT,
        "axes.titlesize": 11, "axes.labelsize": 9, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2, "font.size": 9,
    })


def _save(fig: plt.Figure, path: Path) -> Path:
    """Saves a figure as PNG (140 dpi, tight layout), closes it and returns the path."""
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
