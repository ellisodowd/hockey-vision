"""MCP server that lets an AI agent (e.g. Gemini in Antigravity) label frames in hv-label.

It talks to the running labeler (``./setup.sh`` or ``hv-label``) over localhost, so the agent and the
people labeling in the browser share one project and never overwrite each other. Labels the agent
submits show up in the page within a few seconds, marked "AI", for a person to review and mark done.

Antigravity / any MCP client config (``hv-label mcp-config`` prints it with the right path)::

    {"mcpServers": {"hockey-labeler": {"command": "/path/to/hockey-vision/.venv/bin/hv-label-mcp"}}}

Set ``HV_LABEL_URL`` if the labeler isn't on http://127.0.0.1:8765.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from mcp.server.fastmcp import FastMCP, Image

BASE = os.environ.get("HV_LABEL_URL", "http://127.0.0.1:8765").rstrip("/")

mcp = FastMCP(
    "hockey-labeler",
    instructions=(
        "Tools for labeling ice hockey training frames in the team's hv-label tool. Start with "
        "get_labeling_instructions, then loop: list_frames_to_label -> view_frame -> view_player_crops -> "
        "submit_frame_labels. A person reviews every frame afterwards, so never guess jersey numbers."
    ),
)


class LabelerError(RuntimeError):
    pass


def _http(method: str, path: str, body: Optional[dict] = None, *, raw: bool = False) -> Any:
    req = urllib.request.Request(BASE + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read()).get("error", str(e))
        except Exception:
            msg = str(e)
        raise LabelerError(msg)
    except urllib.error.URLError:
        raise LabelerError(f"the hockey labeler isn't running at {BASE}. Ask the user to start it with "
                           "./setup.sh (or `hv-label`) in the hockey-vision folder, then try again.")
    return data if raw else json.loads(data)


@mcp.tool()
def get_labeling_instructions() -> str:
    """The labeling rules, the team jersey colors for this project, and the workflow. Read this first."""
    return _http("GET", "/api/ai/instructions")["text"]


@mcp.tool()
def set_team_jerseys(home: str, away: str) -> str:
    """Save short descriptions of each team's jerseys, e.g. home='navy with gold numbers',
    away='white with blue numbers'. Ask the user which team is home if you aren't sure."""
    r = _http("POST", "/api/ai/settings", {"home": home, "away": away})
    return f"Saved. Home: {r['home']}. Away: {r['away']}."


@mcp.tool()
def list_frames_to_label(game: Optional[str] = None, limit: int = 10) -> str:
    """Frames that still need labels (not done by a person, not yet labeled by you). Optionally one game."""
    q = urllib.parse.urlencode({k: v for k, v in {"game": game, "limit": limit}.items() if v})
    return json.dumps(_http("GET", f"/api/ai/frames?{q}"), indent=1)


@mcp.tool()
def view_frame(frame_id: str) -> list:
    """The frame with every current box drawn and numbered, plus the box list as JSON (box_id, class,
    team, number, box_2d in 0-1000 coordinates, and frame_version to pass back when submitting).
    Boxes with editable=false were set by a person; leave them alone."""
    info = _http("GET", f"/api/ai/frames/{urllib.parse.quote(frame_id)}")
    img = _http("GET", f"/api/ai/frames/{urllib.parse.quote(frame_id)}/annotated.jpg", raw=True)
    return [Image(data=img, format="jpeg"), json.dumps(info, indent=1)]


@mcp.tool()
def view_player_crops(frame_id: str, box_ids: Optional[list[int]] = None) -> Image:
    """Zoomed-in crops of the given boxes (default: all, up to 36), each captioned 'box N'.
    Use this to read jersey numbers; if the digits aren't clearly legible, the number is 'unknown'."""
    q = "?ids=" + ",".join(str(int(i)) for i in box_ids) if box_ids else ""
    return Image(data=_http("GET", f"/api/ai/frames/{urllib.parse.quote(frame_id)}/crops.jpg{q}", raw=True),
                 format="jpeg")


@mcp.tool()
def submit_frame_labels(frame_id: str, labels: list[dict], frame_version: str, notes: str = "",
                        remove_unlisted: bool = False, model: str = "gemini (antigravity)") -> str:
    """Submit labels for one frame.

    labels: one entry per numbered box, plus entries for people the detector missed:
      {"box_id": 3, "cls": "player", "team": "home", "number": 17}
      {"box_id": 4, "on_ice": false}                       # bench / fans / staff: removes the box
      {"box_id": 5, "cls": "referee", "team": "none", "number": "unknown"}
      {"box_2d": [ymin, xmin, ymax, xmax], "cls": "player", "team": "away", "number": "unknown"}  # new box
    cls: player | goalie | referee. team: home | away | none. number: 0-99 or "unknown" (never guess).
    frame_version: the value from view_frame (protects against the frame changing meanwhile).
    remove_unlisted: also remove detector boxes you didn't mention (only if you checked them all).
    """
    r = _http("POST", f"/api/ai/frames/{urllib.parse.quote(frame_id)}/labels",
              {"labels": labels, "frame_version": frame_version, "notes": notes,
               "remove_unlisted": remove_unlisted, "model": model})
    msg = (f"Saved {frame_id}: {r['labeled']} labeled, {r['removed']} removed, {r['added']} added; "
           f"{r['boxes_now']} boxes now. {r['frames_remaining']} frame(s) left to label.")
    if r["unlabeled_box_ids"]:
        msg += f" Not labeled yet: boxes {r['unlabeled_box_ids']} (submit again with those, or on_ice=false)."
    if r["skipped_human"]:
        msg += f" Skipped person-edited boxes {r['skipped_human']}."
    if r["errors"]:
        msg += " Problems: " + "; ".join(r["errors"])
    return msg


@mcp.tool()
def labeling_progress() -> str:
    """Overall progress: frames done by people, frames labeled by AI and waiting for review, and how often
    reviewers kept the AI's labels."""
    p = _http("GET", "/api/project")
    ai_waiting = sum(1 for f in p["frames"] if f["status"] == "todo" and "autolabel" in f)
    return json.dumps({"frames": p["progress"]["total"], "done_by_people": p["progress"]["done"],
                       "ai_labeled_waiting_review": ai_waiting, "by_game": p["progress"]["by_game"],
                       "review_agreement_with_ai": p.get("ai")}, indent=1)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
