import threading
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

MIN_TRACK_FRAMES = 3
# Ultralytics keeps one global ID counter, so two videos tracked at once would mix IDs.
TRACKER_LOCK = threading.Lock()
DAMAGE_COLUMNS = [
    "id", "class", "first_sec", "last_sec", "frames", "max_confidence",
]


class DamageLog:
    """Merges per-frame tracked boxes into one record per physical damage."""

    def __init__(self) -> None:
        self._tracks: dict[int, dict] = {}

    def add(self, track_id: int, name: str, conf: float, sec: float, crop: np.ndarray) -> None:
        track = self._tracks.setdefault(
            track_id,
            {"votes": defaultdict(float), "first": sec, "frames": 0, "conf": 0.0, "crop": None},
        )
        track["votes"][name] += conf
        track["last"] = sec
        track["frames"] += 1
        if conf > track["conf"]:
            track["conf"] = conf
            # Copy: a slice would keep the whole frame in memory.
            track["crop"] = crop.copy()

    def summary(self, min_frames: int = MIN_TRACK_FRAMES) -> tuple[pd.DataFrame, list[np.ndarray]]:
        """Return the damage table and the best BGR crop for each row."""
        # The ID matches the one drawn on the video, so numbers can have gaps.
        kept = [{"id": i, **t} for i, t in self._tracks.items() if t["frames"] >= min_frames]
        kept.sort(key=lambda t: t["first"])
        rows = [
            {
                "id": t["id"],
                "class": max(t["votes"], key=t["votes"].get),
                "first_sec": round(t["first"], 2),
                "last_sec": round(t["last"], 2),
                "frames": t["frames"],
                "max_confidence": round(t["conf"], 4),
            }
            for t in kept
        ]
        return pd.DataFrame(rows, columns=DAMAGE_COLUMNS), [t["crop"] for t in kept]


def open_video_writer(output_stem: Path, fps: float, width: int, height: int):
    # Browsers play H.264 and VP8 inline; mp4v is a download-only last resort.
    for codec, suffix in (("avc1", ".mp4"), ("VP80", ".webm"), ("mp4v", ".mp4")):
        path = output_stem.with_suffix(suffix)
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*codec), fps, (width, height)
        )
        if writer.isOpened():
            return writer, path
        writer.release()
        path.unlink(missing_ok=True)
    raise RuntimeError("Could not initialize OpenCV VideoWriter.")


def analyze_video(
    weight_path: str,
    video_path: str,
    output_stem: Path,
    conf: float,
    imgsz: int,
    device: str,
    on_progress: Callable[[float], None] = lambda fraction: None,
) -> dict:
    # Tracker state lives on the model, so each video needs its own instance.
    model = YOLO(weight_path)
    cap = cv2.VideoCapture(video_path)
    writer = None
    log = DamageLog()
    frame_count = 0
    start = time.perf_counter()

    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot open uploaded video.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25.0
        max_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if writer is None:
                height, width = frame.shape[:2]
                writer, output_path = open_video_writer(output_stem, fps, width, height)

            result = model.track(
                frame, persist=True, conf=conf, imgsz=imgsz, device=device, verbose=False
            )[0]
            boxes = result.boxes
            # id is None when no box in the frame belongs to a confirmed track.
            if boxes.id is not None:
                for track_id, cls_id, score, (x1, y1, x2, y2) in zip(
                    boxes.id.int().tolist(),
                    boxes.cls.int().tolist(),
                    boxes.conf.tolist(),
                    boxes.xyxy.int().tolist(),
                    strict=True,
                ):
                    log.add(
                        track_id,
                        result.names[cls_id],
                        score,
                        frame_count / fps,
                        frame[y1 : y2 + 1, x1 : x2 + 1],
                    )
            writer.write(result.plot())
            frame_count += 1
            if max_frames > 0:
                on_progress(min(frame_count / max_frames, 1.0))
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if frame_count == 0:
        raise RuntimeError("The uploaded video contains no readable frames.")

    damages, crops = log.summary()
    elapsed = time.perf_counter() - start
    return {
        "damages": damages,
        "crops": crops,
        "frames": frame_count,
        "elapsed_sec": elapsed,
        "pipeline_fps": frame_count / elapsed,
        "output_path": output_path,
    }
