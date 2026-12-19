# Handoff: continue on the PC — build the intern labeler kit

This is for the agent continuing this work on Ellis's PC. Read this first, then `readme.md` (the labeling sections) and `docs/labeling-guide.md`.

## Getting the PC ready

1. Get the code: `git fetch && git checkout browser-labeler`. All work is on that branch (PR #9, not merged yet).
2. Set up: on Windows, `.\setup.ps1`; on Mac or Linux, `./setup.sh --no-open`. Add `pip install -e ".[ocr]"` only if OCR is needed.
3. Copy over files that aren't in git (git-ignored on purpose; Ellis copies them from the Mac):
   - **Required:** `out/best_v2.pt`, the detector. Run `hv-label build-web` once to create `out/best_v2.onnx` from it, or copy `out/web/best_v2.onnx` instead.
   - Optional: `models/parseq_ft_v1/parseq_ft_v1_time.pt` (fine-tuned OCR), `data/` (videos and the labeling project), and `out/best_v1.pt`.
4. Check: `.venv/bin/python -m pytest -q tests/` (on Windows, `.venv\Scripts\python`). Expect 4 failures in `tests/test_label.py` (`test_ocr_review_api`, `test_prelabel_keeps_detector_class`, `test_list_and_resolve_models`, `test_read_numbers_stores_reads_and_exports_them`). They were already failing on `main` from a teammate's commit `da1cbba`, which tests labeler code that was never pushed. Don't fix them; everything else should pass.

## Where things stand

- **The browser labeler is live:** https://hockey-labeler.ellis-odowd.workers.dev (Cloudflare Workers static assets, worker name `hockey-labeler`).
  - The page is `src/label/static/index.html` with `src/label/static/local.js` as an in-browser backend (IndexedDB, onnxruntime-web pre-labeling).
  - `hv-label build-web` builds `out/web-labeler/`. The model ships as 20 MB parts plus `model.json`, because Workers caps files at 25 MiB.
  - Redeploy: `npx wrangler deploy --assets out/web-labeler --name hockey-labeler --compatibility-date 2026-12-01`. Run `npx wrangler login` on the PC first.
- **Labels come back** as JSON (format `hv-label-local/1`). `hv-label import <file> --video <same video>` adds them to the project (`src/label/local_import.py`). It matches frames by time and a 128×64 thumbnail, refuses a different video file, and imports done frames only.
- Each frame records **who labeled it** (`labeled_by`, `done_by`), and `hv-label status` counts done frames per labeler.
- **The MCP agent labeler** (`src/label/mcp_server.py`, `src/label/ai.py`) works only with the local server (`hv-label serve`). It can't work with the browser version.

## The task: the intern labeler kit

Interns label data but aren't on the repo. They want to connect their own AI agent (Antigravity, over MCP) for first-pass suggestions, using their own plan with no API keys. That requires the local server, so build a **small standalone kit**: the local labeler plus MCP, without the rest of the repo.

**What an intern does:**
1. Unzips `hockey-labeler-kit.zip`, then runs `setup.sh` or `setup.ps1` once.
2. Runs `label.sh` or `label.ps1`. The labeler opens in the browser, and they add their game video from their computer through **＋ Games**.
3. Optional: runs `label mcp-config`, pastes the output into Antigravity's MCP settings, and asks the agent to label frames. The suggestions show up marked (AI) for review.
4. Clicks **Send labels**, which saves the same `hv-label-local/1` JSON as the website. Ellis imports it with `hv-label import`, so there's one import path for both.

**How to build it:**
- Add **`hv-label build-kit [--out out/hockey-labeler-kit.zip] [--model ...]`**. It copies only what the labeler needs: the server, page (static `index.html`), MCP server and AI agent API, project, sampling, `frames.py`, and their imports. Trace the imports; avoid `export`, `ocr`, `track`, `detect` and `identify` if possible. Bundle the ONNX model, setup and run scripts for Mac and Windows, a `requirements.txt`, `docs/labeling-guide.md` rewritten for the kit, and a version string.
- **Pre-label with onnxruntime instead of Ultralytics and PyTorch** so the install stays small (about 50 MB instead of a few GB). Do it in Python like `detect()` in `local.js`: letterbox to 1280 (gray 114, centered), output `[1, 7, N]` = cx, cy, w, h plus 3 class scores, conf 0.25, per-class NMS at IoU 0.7. Plug it in as the `detect` function `sample_video` takes, with a `names` attribute `{0: player, 1: goalie, 2: referee}`. Check that its boxes match the `.pt` model on a frame (the browser version reached a median IoU of about 0.98).
- Add a **"Send labels" export to the server** that writes the `hv-label-local/1` format: `videos[game]` with `file_name`, `file_size`, `width`, `height`; and per frame `t`, `media_time` (`= frame / fps`), `status`, `boxes`, `labeled_by`, `done_by` and `thumb`, a base64 128×64 grayscale image made the same way as `_thumb` in `local_import.py`. In kit mode, hide the full Export, Numbers and OCR buttons.
- Requirements: Python 3.10 or newer, `opencv-python-headless`, `numpy`, `onnxruntime`, `mcp`, `typer`, plus whatever the server imports. Test a clean install in a new venv from the zip on Mac and Windows if possible.
- Test end to end: build the kit, install it in a temporary folder, add `data/cal_vs_ucsd_demo_clip.mp4` (if copied over), label a frame through the API, export, and run `hv-label import` into a scratch project (**never** the real `data/labeling`). Add pytest coverage for the ONNX detector decode and the export format.
- Send the zip privately (Google Drive), since it contains the model.

## Rules

- Work on `browser-labeler` or a new branch from it. Commit or push only when Ellis asks. **No Claude co-author or "Generated with" lines** in commits or PRs.
- Never commit data, weights, `out/`, `models/` or `.wrangler/`.
- Keep `notebooks/01_explore.ipynb` outputs out of commits.
- Don't change `src/identify/`, `src/track/` or `src/rink/` (other people own them).
