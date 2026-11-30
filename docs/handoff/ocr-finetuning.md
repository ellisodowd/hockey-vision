# Handoff: fine-tuning the jersey-number reader (OCR)

This is for the agent picking up jersey-number OCR in this repo. Read it first, then the "Player identity" section of `readme.md` and `src/identify/`.

## Goal

Read a player's **jersey number (0–99) from a torso crop**, and say **"can't tell"** when it isn't legible. The tracker uses this to give each track a player identity (`src/identify/identity.py`), and from that come per-player stats (speed, time on ice, shifts).

Saying "can't tell" correctly matters as much as reading correctly. The identity state machine only locks a number after several agreeing confident reads, so a reader that confidently guesses wrong does more damage than one that abstains.

Others are working on the detector and the tracker at the same time. Don't change `src/track/`, `src/detect/` or `src/label/`. Your code goes in `src/identify/` (plus notebooks and docs). If you need something elsewhere, write it down for the humans.

## Data you have

**`hockey_dataset_v2.zip`** is in the shared Google Drive folder `HockeyVision Training Data` (451 MB). It unzips to `hockey/`. It was built for the detector, but every box also has an identity:

- `hockey/identities.csv` has one row per labeled box:
  `video, frame, t, frame_id, split, box_id, class, x1, y1, x2, y2, team, number, visibility`
  - `x1..y2` are **pixel coordinates in the full-resolution frame** (3840×1920).
  - `number` is `0`–`99`, or `unknown` when a person judged it unreadable **in that frame**. Numbers were only entered when legible on that frame, not filled in from knowing who the player is.
  - `team` is `home`, `away` or `none` (referees, who have no numbers; skip `class == referee`).
  - Ignore `visibility`: it's optional and mostly empty.
- `hockey/images/{train,val}/<frame_id>.jpg` are the full 3840×1920 frames. Crop boxes out of these.

What's in it:

| | |
|---|---|
| Boxes | 4,826 total; **744 with a readable number**; the rest are `unknown` or referees |
| Distinct players with a number | 84 (game × team × number) |
| Games | `livebarn_2026_11_14` (Cal vs UCLA) and `ucsd_livebarn_11_7` (Cal vs UCSD); a fixed LiveBarn panorama camera at the same rink |
| Box height (numbered) | median ~120 px, 10th percentile ~75 px, 90th ~250 px at full resolution. Numbers are small, so crops need upscaling. |
| Split (from the detector export) | `split` column: train 638 / val 106 numbered boxes; val = last 15% of each game in time order |

To make crops, use the same function the tracker uses at run time, so training crops match what the reader sees in production:

```python
from identify.crops import torso_crop   # band from 15% to 60% of box height, ±10% width, upscaled to ≥128 px tall
crop = torso_crop(frame_bgr, (x1, y1, x2, y2))
```

If you change the crop (more of the back, different padding), change it in `crops.py` so training and inference stay identical, and tell the humans, because it affects tracking.

### More data that's coming (not shared yet)

The labeler has a **Numbers** tool (`hv-label ocr-crops`, `src/label/ocr.py`). It tracks each labeled player for ±2 s around their frame and saves a torso crop every 0.5 s, with the labeled number as a suggestion. So far that's **about 17,000 crops** from the first 202 frames, but **only the ~2,450 crops at the labeled frames are confirmed**. The ~14,700 tracked crops haven't been reviewed: some show a back turned or a blur, and some are a different player after a tracker switch.

Once reviewed, it exports as `datasets/ocr/<split>/<id>.jpg` + `labels.csv` (`path, label, split, video, frame, team, cls, source, crop_id`; `label` is a number or `unknown`). The humans will share that export when it's ready. Until then:
- **Don't train on unreviewed tracked crops as if they were labeled.**
- They're fine for **semi-supervised** ideas, for example using the suggestion as a weak label with confidence filtering, as long as evaluation uses confirmed labels only.

## Evaluation (set this up first)

Measure on **confirmed labels only**. Report:
1. **Accuracy on readable crops:** the share where the predicted number equals the label.
2. **Abstention on unreadable crops:** the share where the model says "can't tell" (or confidence falls below the threshold you'd ship).
3. **Coverage–accuracy curve** over confidence thresholds (accuracy of the reads you'd accept against the share of readable crops you accept). Pick the operating point with high accuracy, roughly ≥ 95% on accepted reads.

**Splits and leakage.** Cal is the home team in **both** games and the same Cal players appear in each: 15 of about 21 home numbers overlap. So:
- A **random split of crops leaks badly**: the same player, same game, seconds apart, ends up on both sides. Never split by crop.
- The existing `split` column (last 15% of each game) is the minimum.
- The most honest test is **held-out away team**: train on everything except the UCSD away players and test on them. Those are jerseys, fonts and colors the model has never seen. Report this alongside the time split.
- When a third game is labeled, it becomes the test game.

**Baselines to report first**, so fine-tuning has something to beat:
- `EasyOCRBackend` and `PARSeqBackend` (pretrained) in `src/identify/ocr.py`, both restricted to digits.
- Optionally, a vision-language model zero-shot, as an upper-bound reference.

## Approaches, in suggested order

1. **Fine-tune PARSeq** on the crops (a digits-only charset, at most 2 characters). The backend already loads a fine-tuned state dict: `PARSeqBackend(checkpoint="path.pt")`. Save a `state_dict` from the same `torch.hub` model (`baudm/parseq`).
2. **A classifier head:** 100 numbers + "unreadable" (101 classes), or two digit heads plus a length head, on a small pretrained backbone (ResNet or ViT). With about 744 positive examples, heavy augmentation (blur, scale, brightness and contrast, small rotations) and class balancing matter. Number frequency is very uneven: the top numbers have 30+ boxes, many have fewer than 5.
3. **Synthetic data:** render digits onto jersey-colored crops in the team fonts. It helps rare numbers and unseen teams.

The data is small, so start with what pretrained models can do and add the trained parts gradually.

## How it plugs in

The tracker calls an `OCRBackend` (`src/identify/ocr.py`): `read(crops: list[np.ndarray]) -> list[OCRRead(number: int | None, conf: float)]`. Return `number=None` for "can't tell".

To add yours, either:
- wrap a function as `CallableOCR(fn)` with `fn(crop) -> (number or None, conf)`, or
- add a backend class and register it in `build_ocr` (`--ocr <name>` on `hv-track`).

End-to-end check on video:
```
hv-track --source data/<clip>.mp4 --out out/track/ocr_<name> --identify --ocr <name> --classes all [--model <detector .pt>]
```
It writes `<seq>.ids.csv` (state, team and number per frame and track) and `<seq>.events.csv` (lock, verify and reassign events). The number that matters is how many tracks lock to the **correct** number and how often a lock is wrong.

GPU training: there's a Colab workflow for the detector in `notebooks/02_train_colab.ipynb` (Drive mount, unzip, train, save to Drive). Reuse the pattern for an OCR notebook, for example `notebooks/03_train_ocr_colab.ipynb`.

## Ground rules

- **Never commit data, crops or weights.** `data/`, `datasets/`, `out/`, `runs/` and `*.pt` are git-ignored. Weights go to Google Drive (`HockeyVision Training Data/`) or a GitHub release.
- Work on a branch and open a PR. Don't push to `main`.
- **Record each run worth keeping** in `docs/experiments/YYYY-MM-DD_<name>.md`, like `docs/experiments/2026-11-28_yolo26s_1280.md`: setup, split, metrics (accuracy, abstention, coverage), findings, and next steps.
- `.venv/bin/python -m pytest -q tests/` must pass. Set up with `./setup.sh --no-open`.

## What to hand back

1. Baseline numbers for EasyOCR and pretrained PARSeq, on both the time split and the held-out away team.
2. The fine-tuned reader as a backend in `src/identify/ocr.py`, with weights in Drive, and the confidence threshold you recommend.
3. An experiment doc per run.
4. A list of failure cases that more or different labeling would fix (for example "two-digit numbers read as one digit on side views", "white-on-light-blue away jerseys"). Those go back to the labelers.
