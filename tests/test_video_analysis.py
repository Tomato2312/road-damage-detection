import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import video_analysis
from video_analysis import DAMAGE_COLUMNS, DamageLog, analyze_video

CROP = np.zeros((4, 4, 3), np.uint8)


def test_one_damage_over_many_frames_counts_once():
    log = DamageLog()
    for i in range(30):
        log.add(7, "pothole", 0.5 + i / 100, i / 10, CROP + i)
    table, crops = log.summary()
    assert table.to_dict("records") == [
        {"id": 1, "class": "pothole", "first_sec": 0.0, "last_sec": 2.9,
         "frames": 30, "max_confidence": 0.79}
    ]
    assert (crops[0] == 29).all()


def test_short_tracks_are_dropped():
    log = DamageLog()
    log.add(1, "pothole", 0.9, 0.0, CROP)
    log.add(1, "pothole", 0.9, 0.1, CROP)
    table, crops = log.summary()
    assert table.empty and crops == []
    assert list(table.columns) == DAMAGE_COLUMNS


def test_class_is_the_confidence_weighted_majority():
    log = DamageLog()
    for name, conf in [("rutting", 0.9), ("pothole", 0.6), ("pothole", 0.6)]:
        log.add(1, name, conf, 0.0, CROP)
    assert log.summary()[0].loc[0, "class"] == "pothole"


def test_analyze_video_handles_frames_without_track_ids(tmp_path, monkeypatch):
    class FakeModel:
        def __init__(self, _):
            self.frame = 0

        def track(self, image, **_):
            self.frame += 1
            box = [10, 10, 40, 40, 5, 0.8, 0] if self.frame > 2 else [10, 10, 40, 40, 0.8, 0]
            return [Results(image, "", {0: "pothole"}, boxes=torch.tensor([box]))]

    source = tmp_path / "in.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    for _ in range(6):
        writer.write(np.zeros((64, 64, 3), np.uint8))
    writer.release()

    monkeypatch.setattr(video_analysis, "YOLO", FakeModel)
    info = analyze_video("x.pt", str(source), tmp_path / "out", 0.25, 640, "cpu")
    assert info["frames"] == 6
    assert info["damages"]["frames"].tolist() == [4]
    assert info["damages"]["first_sec"].tolist() == [0.2]
    assert info["output_path"].stat().st_size > 0


def test_unreadable_video_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(video_analysis, "YOLO", lambda _: None)
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(RuntimeError, match="Cannot open"):
        analyze_video("x.pt", str(bad), tmp_path / "out", 0.25, 640, "cpu")
