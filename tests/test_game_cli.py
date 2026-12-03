"""hv-game: time parsing, picking the rink calibration, and the rinks/check commands."""
import json

import pytest
import typer
from typer.testing import CliRunner

from game import cli


def test_parse_and_format_time():
    assert cli.parse_time("90") == 90
    assert cli.parse_time("1:30") == 90
    assert cli.parse_time("1:28:00") == 5280
    assert cli.fmt_time(5280) == "1h28m00s"
    with pytest.raises(ValueError):
        cli.parse_time("1:2:3:4")


def test_find_calibration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "calibrations").mkdir()
    for name in ("cal_gcu_10_31_away_livebarn", "ucsd", "ucsd_old"):
        (tmp_path / "calibrations" / f"{name}.json").write_text(json.dumps({"model": {}, "points": []}))
    (tmp_path / "calibrations" / "ucsd.points.json").write_text("{}")
    video = tmp_path / "data" / "cal_gcu_10_31_away_livebarn.mp4"
    assert cli.find_calibration("gcu", video).stem == "cal_gcu_10_31_away_livebarn"   # unique part of the name
    assert cli.find_calibration("ucsd", video).stem == "ucsd"                          # exact name wins
    assert cli.find_calibration(None, video).stem == "cal_gcu_10_31_away_livebarn"     # named after the video
    with pytest.raises(typer.Exit):
        cli.find_calibration("nope", video)
    with pytest.raises(typer.Exit):
        cli.find_calibration("u", video)  # ambiguous
    with pytest.raises(typer.Exit):
        cli.find_calibration(None, tmp_path / "data" / "other_game.mp4")
    assert [p.stem for p in cli.calibrations()] == ["cal_gcu_10_31_away_livebarn", "ucsd", "ucsd_old"]


def test_rinks_and_check_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = CliRunner().invoke(cli.app, ["rinks"])
    assert r.exit_code == 0 and "No calibrations yet" in r.output
    (tmp_path / "calibrations").mkdir()
    (tmp_path / "calibrations" / "arcadia.json").write_text(json.dumps(
        {"model": {}, "points": [], "stats": {"loo_rms_m": 0.52}, "meta": {"video": "data/gcu.mp4"}}))
    r = CliRunner().invoke(cli.app, ["rinks"])
    assert "arcadia" in r.output and "0.52 m" in r.output
    r = CliRunner().invoke(cli.app, ["check"])
    assert r.exit_code == 0 and "rink calibrations: arcadia" in r.output


def test_run_rejects_bad_input(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = CliRunner().invoke(cli.app, ["run", "missing.mp4"])
    assert r.exit_code == 2 and "video not found" in r.output
