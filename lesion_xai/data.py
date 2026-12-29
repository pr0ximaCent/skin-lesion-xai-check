"""Download the skin images, find the expert outlines, and split by lesion.

    python -m lesion_xai.data
"""

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

BASE = "https://isic-archive.s3.amazonaws.com/challenges/2018/"
IMAGES = "ISIC2018_Task3_Training_Input"
TRUTH = "ISIC2018_Task3_Training_GroundTruth"
GROUPS = "ISIC2018_Task3_Training_LesionGroupings.csv"
CLASSES = ("MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC")
SIZE = 224
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])

MASK_HELP = """The expert outlines have to be downloaded by hand:
  1. Open https://doi.org/10.7910/DVN/DBW86T in a browser
  2. Download the lesion segmentations zip
  3. Unpack the PNG files anywhere inside {folder}
File names must look like ISIC_0024306_segmentation.png"""


def _fetch(name, root):
    target = root / name
    if not target.exists():
        print(f"downloading {name}", flush=True)
        part = target.with_suffix(target.suffix + ".part")  # an interrupted download is never mistaken for a full one
        with urllib.request.urlopen(BASE + name, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        part.rename(target)
    return target


def download(root="data"):
    """Fetch images (2.8 GB), diagnoses and lesion groups. Finished parts are skipped."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    _fetch(GROUPS, root)
    for name in (TRUTH, IMAGES):
        done = root / f"{name}.unpacked"
        if not done.exists():
            with zipfile.ZipFile(_fetch(f"{name}.zip", root)) as z:
                z.extractall(root)
            done.touch()
    if not find_masks(root):
        print(MASK_HELP.format(folder=root / "masks"))


def find_masks(root):
    """Map image name to the path of its expert outline."""
    folder = Path(root) / "masks"
    return {p.name[: -len("_segmentation.png")]: p for p in folder.rglob("ISIC_*_segmentation.png")}


def load_table(root="data"):
    """One row per image: name, lesion, class number and image path."""
    root = Path(root)
    truth = pd.read_csv(root / TRUTH / f"{TRUTH}.csv")
    table = truth.merge(pd.read_csv(root / GROUPS)[["image", "lesion_id"]], on="image", validate="one_to_one")
    table["label"] = table[list(CLASSES)].to_numpy().argmax(1)
    table["path"] = [str(root / IMAGES / f"{i}.jpg") for i in table["image"]]
    return table[["image", "lesion_id", "label", "path"]]


def split_by_lesion(table, seed=0):
    """70/15/15. All photos of one lesion stay together, so none leaks into the test set."""
    first = GroupShuffleSplit(1, test_size=0.3, random_state=seed)
    train, rest = next(first.split(table, groups=table["lesion_id"]))
    second = GroupShuffleSplit(1, test_size=0.5, random_state=seed)
    val, test = next(second.split(rest, groups=table["lesion_id"].iloc[rest]))
    return {"train": table.iloc[train], "val": table.iloc[rest[val]], "test": table.iloc[rest[test]]}


def load_image(path):
    """Return a normalised [3, SIZE, SIZE] tensor."""
    image = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255
    return (x - MEAN[:, None, None]) / STD[:, None, None]


def load_mask(path):
    """Return a [SIZE, SIZE] array that is True inside the lesion."""
    mask = Image.open(path).convert("L").resize((SIZE, SIZE), Image.NEAREST)
    return np.asarray(mask) > 127


def to_picture(x):
    """Undo the normalisation, for display."""
    return (x.cpu() * STD[:, None, None] + MEAN[:, None, None]).clamp(0, 1).permute(1, 2, 0).numpy()


class LesionImages(Dataset):
    def __init__(self, table, augment=False):
        self.table, self.augment = table.reset_index(drop=True), augment

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        x = load_image(self.table["path"][i])
        if self.augment:  # a lesion has no natural up or left
            x = torch.rot90(x, int(torch.randint(4, ())), (1, 2))
            x = x.flip(2) if torch.rand(()) < 0.5 else x
        return x, int(self.table["label"][i])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    root = p.parse_args().data
    download(root)
    print({k: len(v) for k, v in split_by_lesion(load_table(root)).items()}, "images;", len(find_masks(root)), "outlines")
