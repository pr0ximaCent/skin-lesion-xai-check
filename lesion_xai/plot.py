"""Turn the saved numbers into the README figures and table.

    python -m lesion_xai.plot
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .model import LAYERS

NAMES = {"gradcam": "Grad-CAM", "gradient": "Smoothed gradients", "centre": "Centre blob", "uniform": "Flat map"}
COLORS = {"gradcam": "#257de0", "gradient": "#f47230", "centre": "#8a8a8a", "uniform": "#8a8a8a"}


def _clean(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=axis, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def draw_panel(axes, picture, mask, heatmaps):
    """Image, expert outline, then one heatmap per method, all with the outline on top."""
    axes[0].imshow(picture)
    axes[0].set_title("Image", fontsize=11)
    axes[1].imshow(picture)
    axes[1].contour(mask, [0.5], colors=["#00b894"], linewidths=2)
    axes[1].set_title("Expert outline", fontsize=11)
    for ax, (name, heat) in zip(axes[2:], heatmaps.items()):
        ax.imshow(picture)
        ax.imshow(heat, cmap="inferno", alpha=0.55)
        ax.contour(mask, [0.5], colors=["white"], linewidths=1.5)
        ax.set_title(name, fontsize=11)
    for ax in axes:
        ax.set_axis_off()


def make_all(results="results"):
    results = Path(results)
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    pointing = pd.read_csv(results / "pointing.csv").groupby("method")[["hit", "inside"]].mean() * 100
    order = [m for m in ("uniform", "centre", "gradient", "gradcam") if m in pointing.index]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True, layout="constrained")
    for ax, column, title in zip(axes, ("hit", "inside"), ("Hottest pixel is on the lesion (%)", "Share of heat on the lesion (%)")):
        ax.barh(range(len(order)), pointing.loc[order, column], 0.6, color=[COLORS[m] for m in order])
        for i, m in enumerate(order):
            ax.text(pointing.loc[m, column] + 1.5, i, f"{pointing.loc[m, column]:.0f}", va="center")
        ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
        ax.set_xlim(0, 112)
        ax.set_title(title, loc="left", fontsize=11)
        _clean(ax, "x")
    fig.savefig(figures / "pointing.png", dpi=160)
    plt.close(fig)

    df = pd.read_csv(results / "scrambling.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    for method in [m for m in ("gradcam", "gradient") if m in set(df["method"])]:
        g = df[df["method"] == method].groupby("depth")["similarity"]
        y = [1.0, *g.mean()]
        ax.plot(range(len(y)), y, color=COLORS[method], linewidth=2, marker="o", markersize=7, label=NAMES[method])
        ax.fill_between(range(len(y)), [1.0, *g.quantile(0.25)], [1.0, *g.quantile(0.75)], color=COLORS[method], alpha=0.15, linewidth=0)
    ax.axhline(0, color="#8a8a8a", linewidth=1)
    ax.set_xticks(range(len(LAYERS) + 1), ["trained", *LAYERS])
    ax.set_xlabel("Weights scrambled from the output back to this layer")
    ax.set_ylabel("Similarity to the original heatmap")
    ax.legend(frameon=False)
    _clean(ax)
    fig.savefig(figures / "scrambling.png", dpi=160)
    plt.close(fig)

    bins = pd.read_csv(results / "calibration.csv") * [100, 100, 1]
    fig, ax = plt.subplots(figsize=(4.8, 4.6), layout="constrained")
    ax.plot([0, 100], [0, 100], color="#8a8a8a", linewidth=1)
    ax.text(30, 33, "perfectly honest", rotation=45, color="#666666", fontsize=9, ha="center")
    ax.plot(bins["confidence"], bins["accuracy"], color="#257de0", linewidth=2, marker="o", markersize=7)
    ax.set_xlim(0, 102), ax.set_ylim(0, 102)
    ax.set_xlabel("Model's confidence (%)")
    ax.set_ylabel("How often it is right (%)")
    _clean(ax)
    fig.savefig(figures / "confidence.png", dpi=160)
    plt.close(fig)

    final = df[df["depth"] == df["depth"].max()].groupby("method")["similarity"].mean()
    lines = ["| Heatmap | Hottest pixel on lesion | Heat on lesion | Similarity after full scrambling |", "|---|---|---|---|"]
    for m in reversed(order):
        last = f"{final[m]:.2f}" if m in final.index else "not applicable"
        lines.append(f"| {NAMES[m]} | {pointing.loc[m, 'hit']:.0f}% | {pointing.loc[m, 'inside']:.0f}% | {last} |")
    error = json.loads((results / "calibration.json").read_text())["expected_calibration_error"]
    lines += ["", f"Calibration error: {error:.1%}"]
    if (results / "classifier.json").exists():
        c = json.loads((results / "classifier.json").read_text())
        lines += ["", f"Classifier on the test set: accuracy {c['accuracy']:.1%}, balanced accuracy {c['balanced_accuracy']:.1%}"]
    (results / "table.md").write_text("\n".join(lines) + "\n")
    return figures


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    print(f"saved figures in {make_all(p.parse_args().results)}")
