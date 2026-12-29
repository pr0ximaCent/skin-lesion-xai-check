"""Train the classifier and save its test-set probabilities.

    python -m lesion_xai.train              # full training
    python -m lesion_xai.train --quick      # 200 images, 1 epoch, to check the setup
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader

from .data import CLASSES, LesionImages, load_table, split_by_lesion
from .model import build_model


@torch.no_grad()
def predict(net, loader, device):
    """Return (probabilities, true labels)."""
    net.eval()
    parts = [(net(x.to(device)).softmax(1).cpu(), y) for x, y in loader]
    return torch.cat([p for p, _ in parts]).numpy(), torch.cat([y for _, y in parts]).numpy()


def fit(net, train_set, val_set, epochs=10, lr=1e-4, batch_size=32, workers=0, seed=0, log=print):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net.to(device)
    counts = np.bincount(train_set.table["label"], minlength=len(CLASSES))
    # Two thirds of the images are ordinary moles, so rare diagnoses count for more.
    weight = torch.tensor(np.sqrt(counts.sum() / np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=(weight / weight.mean()).to(device))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    train = DataLoader(train_set, batch_size, shuffle=True, num_workers=workers, drop_last=len(train_set) > batch_size)
    val = DataLoader(val_set, batch_size, num_workers=workers)
    best, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        net.train()
        for x, y in train:
            opt.zero_grad()
            loss_fn(net(x.to(device)), y.to(device)).backward()
            opt.step()
        p, y = predict(net, val, device)
        score = balanced_accuracy_score(y, p.argmax(1))
        log(f"epoch {epoch:2d}  validation balanced accuracy {score:.3f}")
        if score > best:
            best, best_state = score, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    return net


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32, help="lower this if the GPU runs out of memory")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    table = load_table(args.data)
    if args.quick:
        table, args.epochs = table.sample(200, random_state=0), 1
    split = split_by_lesion(table)
    net = fit(build_model(), LesionImages(split["train"], augment=True), LesionImages(split["val"]),
              args.epochs, batch_size=args.batch_size, workers=args.workers)

    device = next(net.parameters()).device
    prob, y = predict(net, DataLoader(LesionImages(split["test"]), args.batch_size), device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out / "model.pt")
    np.savez_compressed(out / "test_predictions.npz", image=split["test"]["image"].to_numpy(dtype=str), prob=prob, label=y)
    accuracy = {"accuracy": float((prob.argmax(1) == y).mean()),
                "balanced_accuracy": float(balanced_accuracy_score(y, prob.argmax(1)))}
    (out / "classifier.json").write_text(json.dumps(accuracy, indent=2))
    print(f"test: {accuracy}\nsaved results in {out}")


if __name__ == "__main__":
    main()
