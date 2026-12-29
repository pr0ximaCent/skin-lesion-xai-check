"""The three checks.

1. Pointing: does the heatmap fall on the lesion the expert outlined?
2. Scrambling: does the heatmap change when the model's weights are destroyed?
3. Confidence: when the model says 90%, is it right 90% of the time?

    python -m lesion_xai.checks              # after training
    python -m lesion_xai.checks --images 20  # faster, to check the setup
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from .data import SIZE, find_masks, load_image, load_mask, load_table
from .explain import METHODS, centre_map
from .model import LAYERS, build_model


def pointing_scores(heatmap, mask):
    """hit: is the hottest pixel on the lesion? inside: share of the heat on the lesion."""
    peak = np.unravel_index(heatmap.argmax(), heatmap.shape)
    total = heatmap.sum()
    return {"hit": float(mask[peak]), "inside": float(heatmap[mask].sum() / total) if total > 0 else 0.0}


def scramble(net, seed=0):
    """Yield (layer name, network) with layers randomised one by one, output first."""
    broken = copy.deepcopy(net)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        for name in LAYERS:
            for module in getattr(broken, name).modules():
                if hasattr(module, "reset_parameters"):
                    module.reset_parameters()
            yield name, broken.eval()


def similarity(a, b):
    """Rank correlation: 1 means the same heatmap, 0 means unrelated."""
    a, b = a[::4, ::4].ravel(), b[::4, ::4].ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(spearmanr(a, b).statistic)


def calibration(prob, label, n_bins=10):
    """Return (per-bin table, expected calibration error)."""
    confidence, correct = prob.max(1), prob.argmax(1) == label
    which = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    rows = [
        {"confidence": confidence[which == b].mean(), "accuracy": correct[which == b].mean(), "count": int((which == b).sum())}
        for b in range(n_bins) if (which == b).any()
    ]
    df = pd.DataFrame(rows)
    error = float((df["count"] / len(label) * (df["confidence"] - df["accuracy"]).abs()).sum())
    return df, error


def run_checks(net, cases, out):
    """`cases` is a list of (name, image tensor, lesion mask). Saves two tables."""
    device = next(net.parameters()).device
    net.eval()
    centre = centre_map(SIZE)
    broken = [(name, copy.deepcopy(n)) for name, n in scramble(net)]
    pointing, scrambling = [], []
    for name, x, mask in cases:
        x = x.to(device)
        with torch.no_grad():
            target = int(net(x[None]).argmax())
        pointing.append({"image": name, "method": "centre"} | pointing_scores(centre, mask))
        # A flat map spreads its heat evenly, so its scores equal the lesion's share of the image.
        area = float(mask.mean())
        pointing.append({"image": name, "method": "uniform", "hit": area, "inside": area})
        for method, explain in METHODS.items():
            original = explain(net, x, target)
            pointing.append({"image": name, "method": method} | pointing_scores(original, mask))
            for depth, (layer, bad) in enumerate(broken, 1):
                value = similarity(original, explain(bad, x, target))
                scrambling.append({"image": name, "method": method, "depth": depth, "layer": layer, "similarity": value})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pointing).to_csv(out / "pointing.csv", index=False)
    pd.DataFrame(scrambling).to_csv(out / "scrambling.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=int, default=300, help="how many test images to explain")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    out = Path(args.out)

    saved = np.load(out / "test_predictions.npz")
    bins, error = calibration(saved["prob"], saved["label"])
    bins.to_csv(out / "calibration.csv", index=False)
    (out / "calibration.json").write_text(json.dumps({"expected_calibration_error": error}, indent=2))
    print(f"calibration error {error:.3f}")

    masks = find_masks(args.data)
    names = [n for n in saved["image"] if n in masks]
    if not names:
        raise SystemExit("No expert outlines found. Run `python -m lesion_xai.data` for instructions.")
    names = np.random.default_rng(0).permutation(names)[: args.images]
    paths = load_table(args.data).set_index("image")["path"]
    net = build_model(pretrained=False)
    net.load_state_dict(torch.load(out / "model.pt", map_location="cpu", weights_only=True))
    net.to("cuda" if torch.cuda.is_available() else "cpu")
    run_checks(net, [(n, load_image(paths[n]), load_mask(masks[n])) for n in names], out)
    print(f"checked {len(names)} images, saved results in {out}")


if __name__ == "__main__":
    main()
