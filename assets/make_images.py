"""Draw the README images: the cover and the method diagram.

    python assets/make_images.py folder_with_one_image_and_its_outline
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import FancyBboxPatch
from torchvision.models import ResNet18_Weights, resnet18

sys.path.insert(0, str(Path(__file__).parents[1]))
from lesion_xai.data import load_image, load_mask, to_picture
from lesion_xai.explain import gradient_map, grad_cam
from lesion_xai.plot import draw_panel

HERE = Path(__file__).parent
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"


def flow(path, steps, note):
    """Draw the method as a row of boxes. `steps` is a list of (title, detail)."""
    fig, ax = plt.subplots(figsize=(12, 2.9))
    n = len(steps)
    for i, (title, detail) in enumerate(steps):
        x = i * 1.0
        ax.add_patch(FancyBboxPatch((x, 0), 0.8, 1, boxstyle="round,pad=0,rounding_size=0.04", fc="#f3f7fd", ec=BLUE, lw=1.4))
        ax.text(x + 0.4, 0.8, title, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
        ax.text(x + 0.4, 0.38, detail, ha="center", va="center", fontsize=9.5, color=MUTED, linespacing=1.45)
        if i < n - 1:
            ax.annotate("", (x + 0.985, 0.5), (x + 0.815, 0.5), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.4})
    ax.text(0, -0.2, note, fontsize=10, color=MUTED, va="top")
    ax.set_xlim(-0.03, n - 0.17)
    ax.set_ylim(-0.38, 1.05)
    ax.axis("off")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cover(folder, name="ISIC_0010034"):
    """Heatmaps from a general photo model that has never been trained on skin."""
    x = load_image(Path(folder) / f"{name}.jpg")
    mask = load_mask(Path(folder) / f"{name}_segmentation.png")
    net = resnet18(weights=ResNet18_Weights.DEFAULT).eval()
    with torch.no_grad():
        target = int(net(x[None]).argmax())
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), layout="constrained")
    draw_panel(axes, to_picture(x), mask, {"Grad-CAM": grad_cam(net, x, target), "Smoothed gradients": gradient_map(net, x, target)})
    fig.supxlabel("Example only: these heatmaps come from a general photo model, before any training on skin images.",
                  fontsize=10.5, color=MUTED)
    fig.savefig(HERE / "cover.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cover(sys.argv[1])
    flow(
        HERE / "method.png",
        [
            ("Skin images", "10,015 photos,\n7 diagnoses,\nsplit by lesion"),
            ("Classifier", "ResNet-18,\nfine-tuned"),
            ("Heatmaps", "Grad-CAM and\nsmoothed gradients"),
            ("Three checks", "pointing,\nscrambling,\nconfidence"),
            ("Compare", "against a blob in\nthe centre and\na flat map"),
        ],
        "A heatmap is only useful if it beats a map that never looked at the image.",
    )
