# Hockey Vision

CS180/280A final project (UC Berkeley, Fall 2026) by Nikita Nashenko, Ellis O'Dowd, and Jessica Li.

We use computer vision on Cal Ice Hockey game footage to detect and track players and the puck (YOLO26), identify players by jersey number (OCR), and map them onto a top-down rink with a homography, so we can compute stats like player speed, time on ice, and shifts.

[Link to proposal](https://docs.google.com/document/d/1lznrHTQNxP61BSuNCkVPr8zvCDYgIEyhROrcDW2ItI0/edit?usp=sharing)

## Setup

```
./setup.sh --no-open      # creates .venv and installs everything (re-run any time; it's quick after the first)
source .venv/bin/activate # puts the hv-* commands below on your PATH
```

Put game clips in `data/` (git-ignored), then open `notebooks/01_explore.ipynb` with the `hockey-vision` kernel.

## Command-line tools

All commands take `--help`. A bare model name like `yolo26n.pt` is downloaded by Ultralytics on first use; any other path must exist.

| Command | What it does |
|---|---|
| `hv-detect` | Run a model on a video, image, or folder of images. Writes `det.txt` (MOT format), annotated frames, and `summary.json`. |
| `hv-track` | Detect + track over a clip. Writes `<seq>.txt` (MOT format), `<seq>.mp4`, and `<seq>.json`. |
| `hv-eval` | Score tracks against ground truth (MOTA, IDF1, IDSW, ...). |
| `hv-seq` | Cut a game video into a SoccerNet-style sequence folder to annotate. |
| `hv-label` | Sample frames from game videos, label boxes, team, and jersey number in the browser, and export a YOLO dataset. |

```
# same as the explore notebook: 4 evenly spaced frames
hv-detect --source data/cal_vs_ucsd_demo_clip.mp4 --out out/detect --n-frames 4

# track players over the first 300 frames with our ByteTrack, then with Ultralytics' BoT-SORT as a baseline
hv-track --source data/cal_vs_ucsd_demo_clip.mp4 --out out/track/bytetrack --max-frames 300
hv-track --source data/cal_vs_ucsd_demo_clip.mp4 --out out/track/ul-botsort --tracker ul-botsort --max-frames 300

# once ground truth exists
hv-eval --gt data/tracking/test --pred out/track/bytetrack --out out/eval/bytetrack.json
```

## Labeling data for fine-tuning (`hv-label`)

`hv-label` builds the training data for fine-tuning the detector and the jersey-number reader. To start labeling:

```
./setup.sh
```

The first run creates `.venv`, installs everything, and opens the labeler in your browser. After that, `./setup.sh` (or `hv-label` inside the venv) just opens it. Everything else happens in the page:

1. **＋ Games**: pick a video from `data/`, choose how many frames and which time range (skip warmups), and click **Add game**. Frames are spread evenly over that range and pre-labeled with YOLO "person" boxes.
2. **Label** each frame (the **?** button shows how, and it opens automatically the first time).
3. **Export**: choose which games are train, val, or test, and click **Export**. It writes a YOLO dataset to `datasets/hockey/` and shows the command to fine-tune on it.

The project (sampled frames + labels) lives in `data/labeling/`, which git ignores. Labels save as you go, so you can close the page and come back.

<details><summary>Command-line equivalents (for scripting)</summary>

```
hv-label add    --video data/ucsd_1106.mp4 --game ucsd_1106 --n 200 --start 0:15:00 --end 2:45:00
hv-label serve  [--project data/labeling] [--data data] [--port 8765]
hv-label status
hv-label export --out datasets/hockey --test-game ucla_1114
python -c "from ultralytics import YOLO; YOLO('yolo26s.pt').train(data='datasets/hockey/hockey.yaml', imgsz=1280, epochs=100)"
```
</details>

**On the labeling page**, for every box:
- Set the **class** (player, goalie, referee), the **team** (home, away, none), and the **jersey number**. Leave the number blank if it isn't readable: it's saved as `unknown`.
- **▶ Clip** (or <kbd>V</kbd>) plays a few seconds around the frame so you can catch a number as the player turns. Labels always stay on the sampled frame.
- Box everyone on the ice, then **Remove untouched pre-labels** (<kbd>X</kbd>) clears the bench and fan boxes you didn't edit.
- **Done** (<kbd>Enter</kbd>) only succeeds once every box has a team. Boxes without a number are saved as `unknown`.

The keyboard shortcuts are listed in the page's side panel.

### Labeling in the browser, with no install (for outside labelers)

`hv-label build-web` writes `out/web-labeler/`: the same labeling page running entirely in the browser, with the newest detector exported to ONNX for pre-labeling (onnxruntime-web). Upload the folder to any static host (for example, drag it onto Netlify Drop) and send labelers the link plus `docs/labeling-guide.md`.

Labelers pick a game video on their own computer. Frames are sampled, pre-labeled and labeled in the browser; nothing is uploaded. **Send labels → Download labels** saves a small JSON file (labels plus a thumbnail per frame, no images). To add it to your project, run this with your copy of the same video:

```
hv-label import labels_<game>_<name>.json --video data/<game>.mp4      # --video GAME=PATH if a file has several games
```

The import finds each frame in the video by its time and checks it against the thumbnail, saves the JPEG, and records who labeled it (`hv-label status` counts done frames per labeler). Only done frames are imported; re-importing skips frames already in the project unless `--overwrite` is given. Anyone with the link can download the model file.

### Letting an AI agent label (Gemini in Antigravity, via MCP)

An AI agent can do the first pass through the same labeler: no API key, it uses whatever model your agent runs. It sees each frame with the detector's boxes numbered, zooms in on players to read jersey numbers, and submits labels by box number (or removes bench and fan boxes). Its labels show up in the open page within a few seconds, marked **(AI)**. The frames stay *todo* for a person to review and press **Done**.

1. Start the labeler and add games as usual (`./setup.sh`).
2. Print the MCP server entry and add it to Antigravity's MCP settings (the raw `mcp_config.json` under *Manage MCP Servers*), or to any other MCP client:
   ```
   .venv/bin/hv-label mcp-config
   ```
3. Ask the agent something like: *"Use the hockey-labeler tools to label 20 frames from game livebarn_2026_11_14. Home team wears navy with gold numbers, away wears white and light blue."*
4. Review its frames in the page. `hv-label status` reports how often reviewers kept the AI's class, team and number. Check this on a few dozen frames before trusting it at scale, and label the **test** game yourselves.

The tools: `get_labeling_instructions`, `set_team_jerseys`, `list_frames_to_label`, `view_frame` (numbered boxes), `view_player_crops` (zoomed crops for reading numbers), `submit_frame_labels`, `labeling_progress`. The agent can never change a box a person edited or a frame a person marked done.

### Jersey-number crops for OCR (`/ocr`)

The labeled frames also train the jersey-number reader. A number labeled on one frame belongs to that player for as long as the tracker follows them, so **Numbers** (top bar) → **Generate crops** tracks every labeled player for ±2 s around each *done* frame and saves a torso crop every 0.5 s, with the labeled number as the suggestion. That's about 80 crops per frame, including views where a number hidden on the sampled frame becomes readable.

Review them on the same page, one player at a time. Only mark what's readable *in that crop*:

- <kbd>Enter</kbd>: accept the suggestion.
- Type the digits to correct it.
- <kbd>U</kbd>: unreadable, or the tracker jumped to a different player.
- <kbd>Shift</kbd>+<kbd>Enter</kbd> or <kbd>Shift</kbd>+<kbd>U</kbd>: apply to the rest of that player's crops.

**Export** writes `datasets/ocr/<split>/*.jpg` and `labels.csv`, split the same way as the detector export. From the command line: `hv-label ocr-crops [--model out/best.pt]` and `hv-label ocr-export --out datasets/ocr`.

**Rules:** box *every* person on the ice, including tiny or half-hidden ones (draw where the full body would be). Don't box the bench, fans, or off-ice staff. Boxes go from helmet to skates, without the stick. Players climbing over the boards during a line change count as on the ice once their skates touch it.

**Splitting work:** each labeler labels different games on their own machine, then one person collects the `data/labeling` folders and merges them with `hv-label export --project a --project b ...`. A frame may only appear in one project.

**Output** (`datasets/hockey/`): `images/` and `labels/` in YOLO format (`class x_center y_center w h`, normalized to 0–1; frames with nobody on the ice get an empty label file), `hockey.yaml`, and `identities.csv` with the team and number of every box for OCR training and evaluation. The split is by game: `--test-game` and `--val-game` hold out whole games. Without `--val-game`, the last 15% (`--val-frac`) of each training game's frames, in time order, become validation.

## Player tracking framework (following SoccerNet-Tracking)

Hockey player tracking is multi-object tracking, so we follow the [SoccerNet-Tracking](https://github.com/SoccerNet/sn-tracking) setup: tracking-by-detection, MOTChallenge file formats, and a fixed train/test layout so tracker variants can be compared fairly.

**Pipeline** (`src/track/`): every frame goes through the `Detector` (YOLO, giving `[x1,y1,x2,y2,score,cls]`), then `Tracker.update(dets, frame)` (giving `[x1,y1,x2,y2,id,score,cls]`), then a MOT `.txt` and an annotated video.

- `bytetrack.py`: our ByteTrack, with a Kalman filter and two-stage IoU matching. Low-confidence detections (occluded players, players at the far boards) keep existing tracks alive but never start new ones.
- `registry.py`: trackers by name. New trackers go here and implement the `Tracker` protocol in `base.py`. `ul-bytetrack` and `ul-botsort` run Ultralytics' built-in trackers as a reference.
- `eval/metrics.py`: MOTA/MOTP/IDSW (CLEAR-MOT) and IDF1. SoccerNet ranks by HOTA; that will come from TrackEval once we have labeled sequences, because our files already use its layout.

**Data layout** (same as SoccerNet; see `src/mot_format.py`):

```
data/tracking/{train,test}/<SEQ>/
    img1/000001.jpg ...   seqinfo.ini   gameinfo.ini
    gt/gt.txt             # frame,id,x,y,w,h,conf,-1,-1,-1  (1-based frames)
```

To make ground truth, run `hv-seq --video <game.mp4> --out data/tracking/train --start-s 120` (this makes a 30 s clip, like SoccerNet; `--duration` changes the length). Annotate `img1/` in CVAT, export as MOT 1.1 into `gt/gt.txt`, and record each id's role, team, and jersey in `gameinfo.ini`.

### Player identity: jersey number + team color

`hv-track --identify` runs `IdentityManager` (`src/identify/identity.py`) after the tracker on every frame. Each track carries an identity state, and OCR only runs on tracks whose number is still in doubt:

| State | OCR? | Leaves when |
|---|---|---|
| `unknown` (new track) | yes, on clean crops every `--ocr-every` frames | `--lock-reads` agreeing reads, `--lock-weight` of summed vote weight, at least 70% of the vote weight, number on `--roster` |
| `locked` (`#17W`) | a recheck every `--recheck-every` frames, only on good views | a suspicion trigger fires, or a recheck finds a better-attested number (`reassigned (recheck)`) |
| `verify` (`#17?W`) | yes, with #17 as the prior | 2 reads of #17 confirm it; a different number must clear the full lock bar (this also fixes ID swaps) |
| `skipped` (class check, e.g. a referee) | **no** | its majority class changes to one that is not skipped |

**View quality.** Each OCR read counts as `confidence × quality`, where quality (0–1) is box height divided by `--good-box-h` (capped at 1), times crop sharpness divided by `--sharp-ref` (also capped). Sharpness is the Laplacian variance divided by the pixel variance, so it measures blur, not jersey brightness. One big, sharp view of the back therefore outweighs several small or blurry side views, and a misread from poor views alone rarely reaches `--lock-weight`.

**Rechecks.** A locked track is still read every `--recheck-every` frames (default 30), but only when the view's quality is at least `--recheck-quality`, so rechecks go to moments when the number is likely readable. Votes keep adding up after the lock. When another number has more weight than the locked one and clears the lock bar, the track switches to it. This fixes players who were misread early and whose number becomes clear later. `--recheck-every 0` turns rechecks off. The summary reports `rechecks` per track.

**Class check.** With a detector that has a `referee` class (the fine-tuned model: `--model <best.pt> --classes all --imgsz 1280`), each track's class is decided by majority vote over its frames. Tracks whose class is in `--skip-classes` (default `referee`) go to a `skipped` state: no number reading and no team-color sampling, so referees are never given a number and don't pull on the team colors. A track that is misclassified as a referee for a few frames stays a player. It's on by default; `--no-class-check` turns it off. With the COCO model, which has no `referee` class, it prints a warning and skips nothing.

The suspicion triggers are:
- `reentered`: the tracker re-associated a lost track using motion only.
- `low_score_match` or `weak_match`: the track was kept alive by a weak detection or a low-IoU match.
- `crossed`: the box overlapped another player's box and has now separated.
- `duplicate`: two live tracks claim the same team and number.

A player who leaves the frame for longer than ByteTrack's buffer comes back with a new track ID, starting in `unknown`. Once it locks, the summary groups every track ID with the same team and number into one player.

- **Crops** (`crops.py`): a torso band of the box, upscaled. Only boxes taller than `--min-box-h` that overlap no other track are read.
- **OCR** (`ocr.py`): `--ocr none` (the default) runs everything except reading, and `easyocr` is an off-the-shelf baseline. To plug in any reader (fine-tuned PARSeq, a VLM call), wrap it as `CallableOCR(fn)` where `fn(crop) -> (number or None, conf)`, then register it in `build_ocr`.
- **Team** (`team.py`): a white team (`W`) and an other-color team (`C`), from k-means on each track's median torso color (the whiter cluster is `W`). k-means refits only until the two colors are *set* (well separated and stable over several fits), then never again. After that a track locks its team once it is clearly closer to one color and stops sampling; crossing another player or re-entering unlocks it. `--no-teams` turns this off.
- **Outputs**: `<seq>.ids.csv` (state, team, and number per frame and track), `<seq>.events.csv` (every transition: `new`, `locked`, `verify`, `confirmed`, `reassigned`, with the reason), and an `identity` block in `<seq>.json` listing the track IDs for each player.

```
hv-track --source data/clip.mp4 --out out/track/id --identify --ocr easyocr --roster data/roster.json
```

**Next steps** (roughly the stages of SoccerNet's game-state pipeline):

1. Labeled sequences, plus a fine-tuned detector with hockey classes (player, goalie, referee, puck). COCO `person` also catches fans and the bench.
2. A rink mask, so people in the stands and on the bench are dropped before tracking.
3. Appearance ReID in the association step (DeepSORT/BoT-SORT-style) to fix ID switches in scrums and after line changes.
4. A jersey-number reader that actually works on our crops (fine-tune on labeled torso crops), mapping team clusters to home/away, and a homography onto a top-down rink for speed, TOI, and shifts.
