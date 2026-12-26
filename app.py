import html
import tempfile
import time
from pathlib import Path

import cv2
import streamlit as st
import torch
from ultralytics import YOLO

from video_analysis import TRACKER_LOCK, analyze_video

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "YOLO11s"  # highest test mAP in results/comparison_results.csv
WEIGHT_PATH = str(ROOT / "weights" / MODEL_NAME / "best.pt")
OUTPUT_DIR = ROOT / "results" / "streamlit_video_outputs"
CONFIDENCE = 0.25
IMAGE_SIZE = 640
DEVICE = "0" if torch.cuda.is_available() else "cpu"
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv"]

STYLE = """
<style>
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { max-width: 1120px; padding-top: 0; }
/* The oversized shadow, clipped to the sides, extends the band to the window edges. */
.app-header {
    background: #1062E6; color: #fff; text-align: center; padding: 1.75rem 0;
    box-shadow: 0 0 0 100vmax #1062E6; clip-path: inset(0 -100vmax);
}
.app-header h1 { color: #fff; font-size: 1.75rem; padding: 0; margin: 0 0 .5rem; }
.app-header p { margin: 0; }
.stDownloadButton button, [data-testid="stFileUploader"] button { min-height: 44px; }
button:focus-visible { outline: 3px solid #1F2933 !important; outline-offset: 2px; }
.st-key-result img, .st-key-result video { border: 2px solid #1062E6; border-radius: 6px; }
.st-key-crops img { height: 160px; object-fit: contain; background: #E4E9EE; }
[data-testid="stCaptionContainer"], [data-testid="stImageCaption"],
[data-testid="stCaptionContainer"] *, [data-testid="stImageCaption"] * { color: #4B5865 !important; opacity: 1 !important; }
.stats { background: #fff; border: 1px solid #1062E6; border-radius: 6px; padding: 1rem; }
.stats h2 {
    color: #1062E6; font-size: 1.25rem; padding: 0 0 .5rem; margin: 0 0 .75rem;
    border-bottom: 2px solid #1062E6;
}
.stats dl { margin: 0; padding: 0; }
.stats dl div { background: #F5F7F9; padding: .6rem .75rem; margin: 0 0 .5rem; }
.stats dt, .stats dd { display: inline; margin: 0; }
.stats dt { font-weight: 700; }
</style>
"""


def show_stats(slot, status: str, rows: dict | None = None) -> None:
    items = {
        "Model": MODEL_NAME,
        "Status": status,
        **(rows or {}),
        "Confidence threshold": CONFIDENCE,
    }
    body = "".join(
        f"<div><dt>{html.escape(name)}:</dt> <dd>{html.escape(str(value))}</dd></div>"
        for name, value in items.items()
    )
    slot.html(f'<section class="stats"><h2>Analysis results</h2><dl>{body}</dl></section>')


def analyze(path: str, is_video: bool, on_progress) -> dict:
    if is_video:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        stem = OUTPUT_DIR / f"{MODEL_NAME}_{time.time_ns()}"
        with TRACKER_LOCK:
            info = analyze_video(
                WEIGHT_PATH, path, stem, CONFIDENCE, IMAGE_SIZE, DEVICE, on_progress
            )
        classes, elapsed = info["damages"]["class"].tolist(), info["elapsed_sec"]
        speed = {"Frame rate": f"{info['pipeline_fps']:.1f} frames/s"}
    else:
        # Decoded here because Ultralytics pip-installs a package when it meets an unreadable image.
        image = cv2.imread(path)
        if image is None:
            raise ValueError("The file is not a readable image.")
        start = time.perf_counter()
        # Not cached: one model shared by two sessions fails when both predict at once.
        prediction = YOLO(WEIGHT_PATH).predict(
            image, conf=CONFIDENCE, imgsz=IMAGE_SIZE, device=DEVICE, verbose=False
        )[0]
        elapsed, speed = time.perf_counter() - start, {}
        classes = [prediction.names[i] for i in prediction.boxes.cls.int().tolist()]
        info = {"image": prediction.plot()}

    counts = {name.capitalize(): classes.count(name) for name in sorted(set(classes))}
    info["stats"] = {
        "Damages found": len(classes), **counts, **speed, "Processing time": f"{elapsed:.1f} s"
    }
    return info


def show_damage_list(info: dict) -> None:
    damages, video_path = info["damages"], info["output_path"]
    st.subheader("Damage list")
    if damages.empty:
        st.info("No damage was tracked in this video. Try a closer or sharper recording.")
    else:
        st.dataframe(
            damages,
            width="stretch",
            hide_index=True,
            column_config={
                "id": "ID",
                "class": "Damage",
                "first_sec": st.column_config.NumberColumn("First seen (s)", format="%.1f"),
                "last_sec": st.column_config.NumberColumn("Last seen (s)", format="%.1f"),
                "frames": "Frames",
                "max_confidence": st.column_config.NumberColumn("Confidence", format="%.2f"),
            },
        )

    with st.container(horizontal=True):
        with video_path.open("rb") as file:
            st.download_button("Download video", file, video_path.name, on_click="ignore")
        st.download_button(
            "Download damage list (CSV)",
            damages.to_csv(index=False).encode("utf-8"),
            f"{video_path.stem}.csv",
            "text/csv",
            on_click="ignore",
        )

    cols = st.container(key="crops").columns(4)
    for idx, (row, crop) in enumerate(zip(damages.to_dict("records"), info["crops"], strict=True)):
        cols[idx % 4].image(
            crop,
            channels="BGR",
            caption=f"ID {row['id']}: {row['class']}, {row['first_sec']:.1f} s",
            width="stretch",
        )


st.set_page_config(page_title="Road Damage Detection", layout="wide")
st.html(STYLE)
st.html(
    '<div class="app-header"><h1>Road Damage Detection</h1>'
    "<p>Find cracks and potholes in a road photo or video</p></div>"
)

uploaded = st.file_uploader("Upload a road photo or video", type=IMAGE_TYPES + VIDEO_TYPES)
st.caption("The model can miss faint cracks and small potholes. Check important results by eye.")

if uploaded is None:
    st.session_state.pop("result", None)
    st.stop()

suffix = Path(uploaded.name).suffix.lower()
is_video = suffix.lstrip(".") in VIDEO_TYPES
left, right = st.columns([2, 1])
with left.container(key="result"):
    view = st.empty()
stats = right.empty()

result = st.session_state.get("result")
if result is None or result["file_id"] != uploaded.file_id:
    st.session_state.pop("result", None)
    show_stats(stats, "Analyzing")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        temp.write(uploaded.getbuffer())
    try:
        if is_video:
            view.video(uploaded)
        result = analyze(
            temp.name,
            is_video,
            lambda done: show_stats(stats, f"Analyzing, {done:.0%}"),
        )
    except Exception as exc:
        show_stats(stats, "Failed")
        st.error(f"Could not analyze {uploaded.name}: {exc} Try another file.")
        st.stop()
    finally:
        Path(temp.name).unlink(missing_ok=True)
    result["file_id"] = uploaded.file_id
    st.session_state["result"] = result

show_stats(stats, "Done", result["stats"])
if is_video:
    view.video(str(result["output_path"]))
    show_damage_list(result)
else:
    view.image(result["image"], channels="BGR", caption="Detected damage", width="stretch")
