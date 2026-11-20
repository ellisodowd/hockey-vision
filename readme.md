# Hockey Vision

CS180/280A final project (UC Berkeley, Fall 2026) by Nikita Nashenko, Ellis O'Dowd, and Jessica Li.

We use computer vision on Cal Ice Hockey game footage to detect and track players and the puck (YOLO26), identify players by jersey number (OCR), and map them onto a top-down rink with a homography, so we can compute stats like player speed, time on ice, and shifts.

[Link to proposal](https://docs.google.com/document/d/1lznrHTQNxP61BSuNCkVPr8zvCDYgIEyhROrcDW2ItI0/edit?usp=sharing)

## Setup

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put game clips in `data/` (git-ignored), then open `notebooks/01_explore.ipynb` with the `hockey-vision` kernel.
