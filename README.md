# Is the Heatmap Looking at the Lesion?

**Heatmaps are supposed to show why a model made its decision. This project checks whether they can be trusted.**

![Skin image, expert outline and two heatmaps](assets/cover.png)

*Format example only: these heatmaps come from a general photo model that was never trained on skin images.*

> **Status:** code complete and tested. The full experiment has not been run yet, so there are no results below.

## The question

A model looks at a skin photo and says "melanoma". A heatmap lights up the part of the image that supposedly drove the decision. If it covers the lesion, people tend to trust it.

But a heatmap can look convincing and still mean nothing. Lesions are usually in the middle of the photo, so even a blob drawn in the centre would "find" most of them. This project puts heatmaps through three checks that a meaningless one should fail.

## The three checks

| Check | Question | How it is measured |
|---|---|---|
| **1. Pointing** | Is the heat on the lesion? | Compare with an expert's outline: is the hottest pixel inside, and how much of the heat is inside? |
| **2. Scrambling** | Does the heatmap depend on what the model learned? | Destroy the weights layer by layer. The heatmap should fall apart too. If it stays the same, it was never about the model. |
| **3. Confidence** | When the model says 90%, is it right 90% of the time? | Compare stated confidence with actual accuracy |

Two heatmap methods are tested against two maps that never look at the image:

| Map | What it is |
|---|---|
| **Grad-CAM** | Which regions of the last feature map pushed the decision |
| **Smoothed gradients** | Which pixels change the decision most, averaged over noisy copies |
| **Centre blob** *(reference)* | A fixed blob in the middle of every photo |
| **Flat map** *(reference)* | The same heat everywhere |

**A heatmap only passes the pointing check if it beats the centre blob.**

## Method

![Method](assets/method.png)

- **Model:** ResNet-18, pre-trained on everyday photos, then trained on 7 skin diagnoses
- **Split:** 70% training, 15% validation, 15% test, **by lesion**. The 10,015 photos show only 7,470 lesions, so splitting by photo would leak.
- **Rare diagnoses:** they count for more in training, because two thirds of the photos are ordinary moles
- **Heatmaps:** made for the model's own answer, on 300 test photos

## Results

Not run yet. After running the steps below, these files appear in `results/`:

| File | What it shows | What to look for |
|---|---|---|
| `table.md` | All scores, ready to paste here | Whether each method beats the centre blob |
| `figures/pointing.png` | Heat on the lesion, per method | The gap to the two reference maps |
| `figures/scrambling.png` | Similarity to the original heatmap as layers are destroyed | A good method drops quickly towards 0 |
| `figures/confidence.png` | Confidence against accuracy | Below the diagonal means the model is too sure of itself |
| `pointing.csv`, `scrambling.csv`, `calibration.csv` | The raw numbers | |

A low pointing score has two possible causes: a bad heatmap, or a model that really does look elsewhere, for example at a ruler or hair. Read checks 1 and 2 together.

## How to run

### 1. Set up

Needs Python 3.10 or newer. Tested with Python 3.12.

```bash
git clone https://github.com/pr0ximaCent/skin-lesion-xai-check.git
cd skin-lesion-xai-check
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux or macOS
pip install -r requirements.txt
```

On Windows, `pip` installs the CPU version of PyTorch. For an NVIDIA GPU, use the install command from [pytorch.org](https://pytorch.org/get-started/locally/) first. The code picks the GPU by itself when there is one.

### 2. Check that it works

```bash
pytest                                  # tests on small made-up images
```

### 3. Get the data

```bash
python -m lesion_xai.data               # photos, diagnoses and lesion groups, 2.8 GB
```

The expert outlines have to be downloaded by hand:

1. Open the [dataset page](https://doi.org/10.7910/DVN/DBW86T) in a browser.
2. Download the lesion segmentations zip.
3. Unpack it inside `data/masks/`. File names should look like `ISIC_0024306_segmentation.png`.

Run the data command again to see how many outlines were found.

### 4. Run the experiment

```bash
python -m lesion_xai.train --quick      # optional: 200 photos, to check the setup
python -m lesion_xai.train              # trains the classifier
python -m lesion_xai.checks             # runs the three checks
python -m lesion_xai.plot               # writes the figures and the table
```

| Option | Default | Meaning |
|---|---|---|
| `train --epochs` | 10 | Passes over the training photos |
| `train --batch-size` | 32 | Lower it if the GPU runs out of memory |
| `checks --images` | 300 | How many test photos to explain |

## Files

```
lesion_xai/
  data.py      downloads, outlines and the split by lesion
  model.py     the classifier
  train.py     training and test predictions
  explain.py   the heatmap methods and the centre blob
  checks.py    the three checks (start here)
  plot.py      figures and table
tests/         checks the scores on cases with known answers
assets/        README images and the script that draws them
results/       created by the experiment
```

## Ideas for changing it

| Idea | Where |
|---|---|
| Add another heatmap method | Write a function in `explain.py`, add it to `METHODS`, then a name and color in `plot.py` |
| Compare right and wrong answers | `run_checks` in `checks.py`: save whether the answer was correct |
| Try another network | `build_model` and `LAYERS` in `model.py`, and `net.layer4` in `explain.py` |
| Hide the lesion and see if the answer changes | A fourth check in `checks.py` |
| Fix overconfidence with temperature scaling | `calibration` in `checks.py`, fitted on the validation set |

## Limitations

- Being on the lesion does not prove a heatmap is right. Useful clues can also lie at the border or in the skin around it.
- The outlines are one opinion, not the absolute truth.
- The photos do not cover all skin tones equally, so results may not carry over to everyone.
- This is a learning project, not a medical tool.

## Data

- **Photos and outlines:** [HAM10000](https://doi.org/10.7910/DVN/DBW86T), CC BY-NC 4.0, non-commercial use only. Not stored in this repo.
- **Cover image:** one photo and its outline (ISIC_0010034) from the [ISIC 2018 challenge](https://challenge.isic-archive.com/data/), tasks 1–2. The photo is CC0 (public domain).
