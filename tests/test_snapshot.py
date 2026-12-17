import json
from pathlib import Path

import pandas as pd
import pytest

from airport_agent.errors import RefreshError
from airport_agent.snapshot import commit_snapshot, publish_directory, write_frame, write_manifest


def test_failed_validation_leaves_the_published_snapshot(tmp_path: Path):
    published = tmp_path / "snapshot"
    published.mkdir()
    (published / "marker.txt").write_text("good")
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "manifest.json").write_text("{}\n")
    with pytest.raises((FileNotFoundError, RefreshError, ValueError, KeyError)):
        commit_snapshot(staged, published)
    assert (published / "marker.txt").read_text() == "good"
    assert not (tmp_path / "snapshot" / "manifest.json").exists()


def test_publish_replaces_the_previous_directory(tmp_path: Path):
    published = tmp_path / "snapshot"
    published.mkdir()
    (published / "old.txt").write_text("old")
    staged = tmp_path / "snapshot.staging"
    staged.mkdir()
    (staged / "new.txt").write_text("new")
    publish_directory(staged, published)
    assert (published / "new.txt").read_text() == "new"
    assert not (published / "old.txt").exists()
    assert not staged.exists()
    assert not published.with_name("snapshot.bak").exists()


def test_round_trip_frames_keep_integer_counts(tmp_path: Path):
    frame = pd.DataFrame(
        [{"code": "LAX", "year": 2025, "month": 1, "passengers": 2698719, "seats": 3554783, "departures": 21883, "origin_airport_id": "12892"}]
    )
    write_frame(frame, tmp_path / "traffic.csv")
    write_manifest({"rows": 1}, tmp_path / "manifest.json")
    loaded = pd.read_csv(tmp_path / "traffic.csv")
    assert int(loaded.loc[0, "passengers"]) == 2_698_719
    assert json.loads((tmp_path / "manifest.json").read_text())["rows"] == 1
