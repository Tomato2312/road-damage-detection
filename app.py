import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    import cv2
except Exception as exc:
    cv2 = None
    CV2_IMPORT_ERROR = exc
else:
    CV2_IMPORT_ERROR = None

try:
    import torch
except Exception:
    torch = None

try:
    from ultralytics import YOLO

    from video_analysis import analyze_video
except Exception as exc:
    YOLO = None
    ULTRALYTICS_IMPORT_ERROR = exc
else:
    ULTRALYTICS_IMPORT_ERROR = None

DEFAULT_PROJECT_DIR = str(Path(__file__).resolve().parent)
MODEL_NAMES = ["YOLOv8n", "YOLOv8s", "YOLO11n", "YOLO11s"]

# Ultralytics v8.3+ prefixes detection curves with "Box"; keep legacy names as fallback.
CURVE_CANDIDATES = [
    ("PR Curve", ["BoxPR_curve.png", "PR_curve.png"]),
    ("F1 Curve", ["BoxF1_curve.png", "F1_curve.png"]),
    ("Precision Curve", ["BoxP_curve.png", "P_curve.png"]),
    ("Recall Curve", ["BoxR_curve.png", "R_curve.png"]),
]


st.set_page_config(
    page_title="Road Damage Detection | YOLOv8 & YOLO11",
    layout="wide",
)


def cuda_available() -> bool:
    return bool(torch is not None and torch.cuda.is_available())


def resolve_device(selection: str) -> str:
    if selection == "auto":
        return "0" if cuda_available() else "cpu"
    return selection


@st.cache_resource
def load_model(weight_path: str):
    if ULTRALYTICS_IMPORT_ERROR is not None:
        raise RuntimeError(f"Ultralytics import failed: {ULTRALYTICS_IMPORT_ERROR}")
    return YOLO(weight_path)


def get_project_paths(project_dir: str) -> dict[str, Path]:
    root = Path(project_dir)
    return {
        "root": root,
        "weights": root / "weights",
        "runs_train": root / "runs" / "train",
        "runs_val": root / "runs" / "val",
        "results": root / "results",
        "charts": root / "results" / "charts",
        "comparison_csv": root / "results" / "comparison_results.csv",
        "comparison_xlsx": root / "results" / "comparison_results.xlsx",
        "training_summary_csv": root / "results" / "training_summary.csv",
    }


def model_aliases(model_name: str) -> list[str]:
    aliases = [model_name]
    if model_name.startswith("YOLO11"):
        aliases.append(model_name.replace("YOLO11", "YOLOv11", 1))
    return aliases


def find_best_weight(project_dir: str, model_name: str) -> Path:
    paths = get_project_paths(project_dir)
    candidates: list[Path] = []
    for alias in model_aliases(model_name):
        candidates.append(paths["weights"] / alias / "best.pt")
        candidates.append(paths["runs_train"] / alias / "weights" / "best.pt")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def find_artifact_file(search_dirs: list[Path], filenames: list[str]) -> Path | None:
    for directory in search_dirs:
        for filename in filenames:
            candidate = directory / filename
            if candidate.exists():
                return candidate
    return None


def artifact_search_dirs(project_dir: str, model_name: str) -> list[Path]:
    paths = get_project_paths(project_dir)
    dirs: list[Path] = []
    for alias in model_aliases(model_name):
        dirs.extend(
            [
                paths["charts"] / alias,
                paths["runs_val"] / alias,
                paths["runs_train"] / alias,
            ]
        )
    return dirs


def load_comparison_table(project_dir: str) -> pd.DataFrame | None:
    paths = get_project_paths(project_dir)
    if paths["comparison_csv"].exists():
        return pd.read_csv(paths["comparison_csv"])
    if paths["comparison_xlsx"].exists():
        return pd.read_excel(paths["comparison_xlsx"])
    return None


def save_uploaded_file(uploaded_file, suffix: str) -> str:
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp.write(uploaded_file.getbuffer())
    temp.close()
    return temp.name


def extract_detections_table(result) -> pd.DataFrame:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return pd.DataFrame(columns=["class", "confidence", "x1", "y1", "x2", "y2"])

    names = result.names or {}
    rows = []
    for cls_id, score, coords in zip(
        boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True
    ):
        rows.append(
            {
                "class": names.get(int(cls_id), str(int(cls_id))),
                "confidence": round(float(score), 4),
                "x1": round(float(coords[0]), 1),
                "y1": round(float(coords[1]), 1),
                "x2": round(float(coords[2]), 1),
                "y2": round(float(coords[3]), 1),
            }
        )
    return pd.DataFrame(rows).sort_values("confidence", ascending=False).reset_index(drop=True)


def draw_metric_cards(df: pd.DataFrame) -> None:
    if df is None or df.empty:
        st.warning("No comparison_results.csv or comparison_results.xlsx found in results/.")
        return

    if "mAP50_95" in df.columns:
        best_row = df.sort_values("mAP50_95", ascending=False).iloc[0]
        st.success(
            f"Top model by mAP50-95: {best_row.get('model', 'Unknown')} "
            f"({float(best_row['mAP50_95']):.4f})"
        )

    metric_cols = ["precision", "recall", "mAP50", "mAP50_95"]
    existing = [c for c in metric_cols if c in df.columns]
    if not existing:
        return

    cols = st.columns(len(existing))
    for idx, col_name in enumerate(existing):
        value = pd.to_numeric(df[col_name], errors="coerce").max()
        with cols[idx]:
            st.metric(
                label=f"Best {col_name}",
                value=f"{value:.4f}" if pd.notna(value) else "N/A",
            )


def show_validation_artifacts(project_dir: str, model_name: str) -> None:
    search_dirs = artifact_search_dirs(project_dir, model_name)
    st.caption(
        "Confusion matrices and PR/F1 curves: Czech test split. Training curves: validation split."
    )

    tabs = st.tabs(["Confusion Matrix", "PR / F1 Curves", "Training Curves"])

    with tabs[0]:
        cols = st.columns(2)
        shown = False
        for idx, fname in enumerate(
            ["confusion_matrix_normalized.png", "confusion_matrix.png"]
        ):
            chart_path = find_artifact_file(search_dirs, [fname])
            if chart_path is not None:
                with cols[idx]:
                    st.image(
                        str(chart_path),
                        caption=f"{model_name}: {chart_path.name}",
                        width="stretch",
                    )
                shown = True
        if not shown:
            st.info(
                f"No confusion matrix images found for {model_name} under "
                f"{Path(project_dir) / 'results' / 'charts' / model_name}."
            )

    with tabs[1]:
        cols = st.columns(2)
        shown_count = 0
        for label, filenames in CURVE_CANDIDATES:
            chart_path = find_artifact_file(search_dirs, filenames)
            if chart_path is not None:
                with cols[shown_count % 2]:
                    st.image(
                        str(chart_path),
                        caption=f"{model_name}: {label} ({chart_path.name})",
                        width="stretch",
                    )
                shown_count += 1
        if shown_count == 0:
            st.info(f"No PR, F1, Precision, or Recall curve images found for {model_name}.")

    with tabs[2]:
        results_plot = find_artifact_file(search_dirs, ["results.png"])
        if results_plot is not None:
            st.image(
                str(results_plot),
                caption=f"{model_name}: Training and validation curves",
                width="stretch",
            )
        else:
            st.info(f"No results.png found for {model_name}.")


def predict_image(model, image_path: str, conf: float, imgsz: int, device: str):
    if cv2 is None:
        raise RuntimeError(f"OpenCV import failed: {CV2_IMPORT_ERROR}")
    start = time.perf_counter()
    results = model.predict(
        source=image_path,
        conf=conf,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )
    elapsed = time.perf_counter() - start
    annotated_bgr = results[0].plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    fps = 1.0 / elapsed if elapsed > 0 else 0.0
    return annotated_rgb, elapsed, fps, results[0]


def show_video_report(info: dict) -> None:
    damages = info["damages"]
    st.success(f"Found {len(damages)} distinct damage(s) with {info['model']}.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Distinct damages", len(damages))
    c2.metric("Frames", info["frames"])
    c3.metric("Elapsed", f"{info['elapsed_sec']:.2f} s")
    c4.metric("Pipeline FPS", f"{info['pipeline_fps']:.2f}")

    output_path = info["output_path"]
    st.video(str(output_path))
    d1, d2 = st.columns(2)
    with output_path.open("rb") as video_file:
        d1.download_button("Download annotated video", video_file, output_path.name)
    d2.download_button(
        "Download damage list (CSV)",
        damages.to_csv(index=False).encode("utf-8"),
        f"{output_path.stem}.csv",
        "text/csv",
    )

    if damages.empty:
        st.info("No damage was tracked above the current confidence threshold.")
        return

    left, right = st.columns(2)
    with left:
        st.subheader("Damages by class")
        st.bar_chart(damages["class"].value_counts())
    with right:
        st.subheader("Damages over time")
        st.scatter_chart(
            damages, x="first_sec", y="class", color="class",
            x_label="First seen (s)", y_label="",
        )

    st.subheader("Damage list")
    st.dataframe(damages, width="stretch", hide_index=True)

    st.subheader("Best view of each damage")
    cols = st.columns(4)
    for idx, (row, crop) in enumerate(
        zip(damages.to_dict("records"), info["crops"], strict=True)
    ):
        cols[idx % 4].image(
            crop,
            channels="BGR",
            caption=(
                f"#{row['id']} {row['class']} at {row['first_sec']:.1f}s "
                f"({row['max_confidence']:.2f})"
            ),
            width="stretch",
        )


st.sidebar.title("Configuration")
project_dir = DEFAULT_PROJECT_DIR
paths = get_project_paths(project_dir)

model_name = st.sidebar.selectbox("Model", MODEL_NAMES, index=3)
weight_path = str(find_best_weight(project_dir, model_name))

imgsz = st.sidebar.select_slider(
    "Image size", options=[320, 416, 512, 640, 768, 960], value=640
)
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)

device_options = ["auto", "cpu"] + (["0"] if cuda_available() else [])
device_choice = st.sidebar.selectbox("Inference device", device_options, index=0)
device = resolve_device(device_choice)
st.sidebar.caption(f"Resolved device: {device}")

st.title("Road Damage Detection")
st.caption(
    "Comparative evaluation and interactive inference for YOLOv8 and YOLO11 "
    "across 4 road damage classes."
)

inference_errors: list[str] = []
if ULTRALYTICS_IMPORT_ERROR is not None:
    inference_errors.append(f"ultralytics ({ULTRALYTICS_IMPORT_ERROR})")
if CV2_IMPORT_ERROR is not None:
    inference_errors.append(f"opencv-python ({CV2_IMPORT_ERROR})")
inference_ready = len(inference_errors) == 0

if not inference_ready:
    st.warning(
        "Inference dependencies missing: "
        + ", ".join(inference_errors)
        + ". Comparison tables and evaluation charts remain available; "
        "install requirements.txt to enable live detection."
    )

weight_exists = Path(weight_path).exists()
if not weight_exists:
    st.warning(f"Weight file not found: {weight_path}")

main_tabs = st.tabs(
    [
        "Model Comparison",
        "Image Detection",
        "Video Detection",
        "Evaluation Charts",
        "Project Status",
    ]
)

with main_tabs[0]:
    st.header("Model Comparison")
    comparison_df = load_comparison_table(project_dir)

    if comparison_df is not None and not comparison_df.empty:
        st.caption("Scores on Czech roads, a country not used in training.")
        draw_metric_cards(comparison_df)
        st.dataframe(comparison_df, width="stretch")

        numeric_cols = [
            c
            for c in [
                "mAP50_95",
                "mAP50",
                "precision",
                "recall",
                "inference_ms",
                "end_to_end_fps",
                "end_to_end_ms_per_img",
            ]
            if c in comparison_df.columns
        ]
        if "model" in comparison_df.columns and numeric_cols:
            selected_metric = st.selectbox("Metric to chart", numeric_cols, index=0)
            chart_df = comparison_df[["model", selected_metric]].copy()
            chart_df[selected_metric] = pd.to_numeric(
                chart_df[selected_metric], errors="coerce"
            )
            st.bar_chart(chart_df.set_index("model"))
    else:
        st.warning("No comparison table found in results/.")
        st.code(str(paths["comparison_csv"]))

with main_tabs[1]:
    st.header("Image Detection")
    uploaded_image = st.file_uploader(
        "Upload road image", type=["jpg", "jpeg", "png", "bmp", "webp"]
    )

    if uploaded_image is None:
        st.info("Upload a road surface image to detect cracking or potholes.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Input")
            st.image(uploaded_image, width="stretch")

        if st.button(
            "Run image detection",
            type="primary",
            disabled=(not weight_exists or not inference_ready),
        ):
            temp_image_path = save_uploaded_file(
                uploaded_image, suffix=Path(uploaded_image.name).suffix or ".jpg"
            )
            try:
                with st.spinner(f"Loading {model_name} and running detection..."):
                    model = load_model(weight_path)
                    annotated_rgb, elapsed, fps, first_result = predict_image(
                        model, temp_image_path, conf, imgsz, device
                    )
            except Exception as exc:
                st.error(f"Detection failed: {exc}")
            else:
                with col2:
                    st.subheader("Detections")
                    st.image(annotated_rgb, width="stretch")
                    m1, m2 = st.columns(2)
                    m1.metric("Latency", f"{elapsed * 1000:.1f} ms")
                    m2.metric("Single-image FPS", f"{fps:.2f}")

                det_df = extract_detections_table(first_result)
                if not det_df.empty:
                    st.success(f"Detected {len(det_df)} damage region(s).")
                    st.dataframe(det_df, width="stretch")
                else:
                    st.info("No damage detected above the current confidence threshold.")
            finally:
                Path(temp_image_path).unlink(missing_ok=True)

with main_tabs[2]:
    st.header("Video Detection")
    uploaded_video = st.file_uploader(
        "Upload road video", type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_video is None:
        st.info("Upload a road inspection video to track damage and count each one once.")
    else:
        st.video(uploaded_video)

        if st.button(
            "Run video detection",
            type="primary",
            disabled=(not weight_exists or not inference_ready),
        ):
            temp_video_path = save_uploaded_file(
                uploaded_video, suffix=Path(uploaded_video.name).suffix or ".mp4"
            )
            output_dir = paths["results"] / "streamlit_video_outputs"
            output_dir.mkdir(parents=True, exist_ok=True)
            output_stem = output_dir / f"{model_name}_{time.time_ns()}"
            st.session_state.pop("video_report", None)
            progress = st.progress(0.0)

            try:
                with st.spinner(f"Tracking damage with {model_name}..."):
                    info = analyze_video(
                        weight_path,
                        temp_video_path,
                        output_stem,
                        conf,
                        imgsz,
                        device,
                        progress.progress,
                    )
            except Exception as exc:
                st.error(f"Video detection failed: {exc}")
            else:
                # Kept in the session so download clicks do not discard the report.
                st.session_state["video_report"] = {
                    **info, "model": model_name, "file_id": uploaded_video.file_id
                }
            finally:
                progress.empty()
                Path(temp_video_path).unlink(missing_ok=True)

        report = st.session_state.get("video_report")
        if report is not None and report["file_id"] == uploaded_video.file_id:
            show_video_report(report)

with main_tabs[3]:
    st.header("Evaluation Charts")
    show_validation_artifacts(project_dir, model_name)

with main_tabs[4]:
    st.header("Project Status")
    check_items = {
        "Project root": paths["root"],
        "Weights folder": paths["weights"],
        "Charts folder": paths["charts"],
        "Comparison CSV": paths["comparison_csv"],
        "Training summary CSV": paths["training_summary_csv"],
        "Selected weight": Path(weight_path),
    }

    rows = [
        {"Item": name, "Path": str(path), "Exists": path.exists()}
        for name, path in check_items.items()
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch")

    st.subheader("Trained Models")
    model_rows = []
    for name in MODEL_NAMES:
        best = find_best_weight(project_dir, name)
        model_rows.append(
            {
                "Model": name,
                "Weight Path": str(best),
                "Exists": best.exists(),
                "Charts Found": len(
                    list((paths["charts"] / name).glob("*.png"))
                )
                if (paths["charts"] / name).exists()
                else 0,
            }
        )
    st.dataframe(pd.DataFrame(model_rows), width="stretch")
