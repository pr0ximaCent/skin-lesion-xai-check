import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from lesion_xai import checks, plot
from lesion_xai.data import CLASSES, GROUPS, IMAGES, SIZE, TRUTH, LesionImages, find_masks, load_mask, load_table, split_by_lesion
from lesion_xai.explain import METHODS, centre_map
from lesion_xai.model import LAYERS, build_model
from lesion_xai.train import fit


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return build_model(pretrained=False).eval()


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A tiny copy of the real folder layout: 24 images of 12 lesions."""
    root = tmp_path_factory.mktemp("data")
    (root / IMAGES).mkdir(), (root / TRUTH).mkdir(), (root / "masks" / "inner").mkdir(parents=True)
    rng = np.random.default_rng(0)
    names = [f"ISIC_{24306 + i:07d}" for i in range(24)]
    one_hot = np.eye(7)[np.arange(24) % 7]
    pd.DataFrame(one_hot, columns=CLASSES).assign(image=names).to_csv(root / TRUTH / f"{TRUTH}.csv", index=False)
    pd.DataFrame({"image": names, "lesion_id": [f"HAM_{i // 2}" for i in range(24)]}).to_csv(root / GROUPS, index=False)
    mask = np.zeros((90, 120), dtype=np.uint8)
    mask[30:60, 40:80] = 255
    for n in names:
        Image.fromarray(rng.integers(0, 255, (90, 120, 3), dtype=np.uint8)).save(root / IMAGES / f"{n}.jpg")
        Image.fromarray(mask).save(root / "masks" / "inner" / f"{n}_segmentation.png")
    return root


def test_no_lesion_is_in_two_splits(folder):
    split = split_by_lesion(load_table(folder))
    lesions = [set(split[k]["lesion_id"]) for k in ("train", "val", "test")]
    assert not (lesions[0] & lesions[1] or lesions[0] & lesions[2] or lesions[1] & lesions[2])
    assert sum(len(s) for s in split.values()) == 24


def test_masks_are_found_and_line_up_with_the_image(folder):
    masks = find_masks(folder)
    assert len(masks) == 24
    mask = load_mask(masks["ISIC_0024306"])
    assert mask.shape == (SIZE, SIZE) and mask[SIZE // 2, SIZE // 2] and not mask[0, 0]


def test_pointing_scores_on_known_heatmaps():
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    mask[100:120, 100:120] = True
    assert checks.pointing_scores(mask.astype(float), mask) == {"hit": 1.0, "inside": 1.0}
    assert checks.pointing_scores((~mask).astype(float), mask) == {"hit": 0.0, "inside": 0.0}
    assert checks.pointing_scores(centre_map(SIZE), mask)["hit"] == 1.0


@pytest.mark.parametrize("method", METHODS)
def test_heatmaps_have_the_right_size_and_range(net, method):
    heat = METHODS[method](net, torch.randn(3, SIZE, SIZE), 2)
    assert heat.shape == (SIZE, SIZE) and heat.min() >= 0 and heat.max() <= 1


def test_scrambling_goes_layer_by_layer_and_leaves_the_original_alone(net):
    before = net.conv1.weight.clone()
    seen = []
    for name, broken in checks.scramble(net):
        seen.append(name)
        assert not torch.equal(broken.fc.weight, net.fc.weight)
        assert torch.equal(broken.conv1.weight, net.conv1.weight) == (name != "conv1")
    assert tuple(seen) == LAYERS and torch.equal(before, net.conv1.weight)


def test_calibration_error_on_known_cases():
    label = np.zeros(100, dtype=int)
    sure = np.tile([1.0, 0.0], (100, 1))
    assert checks.calibration(sure, label)[1] == pytest.approx(0)
    label[:50] = 1  # still 100% sure, but right only half the time
    assert checks.calibration(sure, label)[1] == pytest.approx(0.5)


def test_training_step_changes_the_weights(folder):
    table = load_table(folder)
    model = build_model(pretrained=False)
    before = model.fc.weight.detach().clone()
    fit(model, LesionImages(table[:8], augment=True), LesionImages(table[8:12]), epochs=1, batch_size=4, log=lambda *_: None)
    assert not torch.equal(before, model.fc.weight.cpu())


def test_checks_and_figures_write_every_output(net, tmp_path):
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    mask[80:140, 80:140] = True
    checks.run_checks(net, [("a", torch.randn(3, SIZE, SIZE), mask)], tmp_path)
    prob = np.random.default_rng(0).dirichlet(np.ones(7), 50)
    bins, error = checks.calibration(prob, np.zeros(50, dtype=int))
    bins.to_csv(tmp_path / "calibration.csv", index=False)
    (tmp_path / "calibration.json").write_text(json.dumps({"expected_calibration_error": error}))
    figures = plot.make_all(tmp_path)
    assert {f.name for f in figures.iterdir()} == {"pointing.png", "scrambling.png", "confidence.png"}
    assert "Grad-CAM" in (tmp_path / "table.md").read_text()
