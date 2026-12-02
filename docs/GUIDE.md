# How to run hockey-vision

Everything runs from a terminal (PowerShell on Windows) opened in the repo folder. You don't need Claude for any of it.

```powershell
cd C:\Users\<you>\Desktop\hockey-vision
```

There are three kinds of steps:

| When | What | Command |
|---|---|---|
| Once per computer | Install everything | `setup.ps1` |
| Once per rink | Calibrate that rink's camera | `hv-rink verify` |
| Every time | Run a game clip: players on the rink | `hv-game run` |

---

## 1. Once per computer: setup

**1.1** Put the files in place (they're too big for git; get them from the team Drive):

| File | Put it at |
|---|---|
| Game videos (`.mp4`) | `data\` |
| Detector weights (Ellis, `s1280_v2/weights/best.pt`) | `models\detector_v2\weights\best.pt` |
| Jersey reader (Jessica, `parseq_ft_v1_time.pt`) | `models\parseq_ft_v1\parseq_ft_v1_time.pt` |

**1.2** Run the setup script:

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

It installs the packages, the GPU version of PyTorch if you have an NVIDIA card, and adds the `hv-*` commands to your PATH. It ends with a checklist. **Close the terminal and open a new one** afterwards so the commands are found.

**1.3** Check everything is ready (any time):

```powershell
hv-game check
```

Every line should say `ok`. Lines that say `NO` tell you how to fix them.

> Mac/Linux: `./setup.sh --no-open`, then `source .venv/bin/activate` and `pip install -e ".[ocr]"`. The commands below are the same.

---

## 2. Once per rink: calibrate the camera

LiveBarn cameras are fixed, so each rink is calibrated once and every game there reuses it. If a rink already shows up in `hv-game rinks`, skip this.

**2.1** See which rinks are done:

```powershell
hv-game rinks
```

**2.2** Open the calibration page on a frame with clear lines (`--time` is where in the video; `--out` names the rink):

```powershell
hv-rink verify --video data\ucsd_livebarn_11_7.mp4 --time 0:05:00 --out calibrations\ucsd.json
```

A browser page opens. To start from another rink's points instead of from scratch, click **Saved…** and **Load** one.

**2.3** On the page:

1. Click a landmark on the rink diagram (right), then click the same spot in the camera view (left). Do this for at least 8 spread-out points: faceoff dots, where lines meet the boards, goal posts.
2. The fitted rink lines appear over the video. Drag the **small white squares** on any line or circle onto the painted line. Drag **hollow circles** (unplaced landmarks) to where that spot really is.
3. For LiveBarn panoramas, set **lens** to `k1k2k3` and **warp** to `10`.
4. Work on the near boards area last: trace the near circles and the lower ends of the goal and blue lines.
5. Click **Leave-one-out**: under about 0.6 m is good.
6. Click **Accept & save**.

Mistakes: **Undo** (Ctrl+Z), Delete removes a selected point, **Reset…** clears.

**2.4** Check it:

```powershell
hv-rink info calibrations\ucsd.json
```

Commit the new `calibrations\*.json` so the team has it.

---

## 3. Every time: run a game clip

```powershell
hv-game run data\cal_gcu_10_31_away_livebarn.mp4 --from 1:28:00 --to 1:31:00 --rink gcu
```

- `--from` / `--to`: times in the video, `H:MM:SS`. Leave out `--to` for 1 minute.
- `--rink`: which calibration, any unique part of its name (`hv-game rinks` lists them). If the calibration is named after the video, you can leave it out.

What it does:

1. **Detect** every player, goalie and referee in each frame (Ellis's detector).
2. **Track** them from frame to frame, so each person keeps an ID.
3. **Identify**: split the two teams by jersey color and read jersey numbers (Jessica's reader).
4. **Map to the rink**: take the point where each player's skates touch the ice and convert it to rink meters using the calibration.
5. **Render** a video: the camera on top, a top-down rink with a dot per player below.

It prints where the output went, by default `out\<video>\<from>-<to>\`:

| File | What's in it |
|---|---|
| `<video>.rink.mp4` | camera view above, top-down rink below |
| `<video>.rink.csv` | for every player in every frame: rink x/y in meters, team, number |
| `<video>.mp4` | camera view with boxes and track IDs |
| `<video>.txt`, `.ids.csv`, `.json` | raw tracking output (boxes, identities, run summary) |

Speed on a TITAN Xp: about 11 frames/s for tracking + numbers, plus about 1 minute per minute of video for the rink video. A 3-minute clip takes about 10 minutes.

Useful options:

| Option | Effect |
|---|---|
| `--no-numbers` | skip jersey reading (faster; teams still split by color) |
| `--no-video` | skip the rendered video, only write the CSVs |
| `--roster roster.json` | only accept numbers on the roster: `{"home": [2, 7, 17], "away": [4, 11]}` |
| `--out folder` | choose the output folder |

---

## Troubleshooting

| Message | Fix |
|---|---|
| `hv-game` / `hv-rink` "is not recognized" | Run `setup.ps1`, then open a **new** terminal. Or use `python -m game.cli` / `python -m rink.cli`. |
| `which rink? Pass --rink NAME` | Add `--rink <name>` (see `hv-game rinks`), or calibrate this rink (step 2). |
| `Missing dependencies: pytorch_lightning, timm` | `python -m pip install -e ".[ocr]"` (setup.ps1 does this). |
| `unknown class 'person'` (with `hv-track`) | Add `--classes all` when using the team's detector. `hv-game` does this for you. |
| `GPU: not used` in `hv-game check` | Run `setup.ps1` again. It installs the GPU build when it sees an NVIDIA card. |

The lower-level commands (`hv-track`, `hv-rink project`, `hv-label`, `hv-eval`) are still there for experiments; see the main readme.
