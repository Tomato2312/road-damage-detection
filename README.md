# Road Damage Detection (YOLOv8 & YOLO11)

Object detection benchmark and Streamlit inspection app for identifying seven types of road surface damage from street-level images and video. Four Ultralytics architectures (`YOLOv8n`, `YOLOv8s`, `YOLO11n`, and `YOLO11s`) were trained for 100 epochs under identical hyperparameters on 3,912 annotated images and evaluated on accuracy, per-class recall, and inference latency.

## Dataset and Classes

The dataset (`road-damage-det` on Roboflow, 3,912 images split 70 / 20 / 10 into 2,738 train, 783 validation, and 391 test images) covers seven road damage classes:

- `alligator cracking`
- `edge cracking`
- `longitudinal cracking`
- `patching`
- `pothole`
- `rutting`
- `transverse cracking`

To download the dataset when reproducing training in `notebooks/02_train_yolo11_colab.ipynb`, set `ROBOFLOW_API_KEY` as an environment variable or Colab Secret rather than hardcoding credentials in notebook cells.

## Training Configuration

All four models were trained from COCO-pretrained checkpoints with Ultralytics and PyTorch using the same optimization settings:

- Input resolution: `640 x 640`, batch size `16`, `100` epochs, early-stopping patience `20`
- Optimizer: `AdamW` (`lr0 = 0.001`), cosine learning-rate schedule (`cos_lr = True`), automatic mixed precision (`amp = True`)
- Hardware: NVIDIA GeForce RTX 4060 Laptop GPU (local runs and inference benchmark) and Google Colab Tesla T4 (YOLO11 training runs)

## Benchmark Results

Metrics below come from `results/comparison_results.csv` and `results/training_summary.csv`. End-to-end inference speed was measured on all 391 test images (`batch = 1`, 10-image warm-up on RTX 4060 Laptop GPU) including disk I/O, preprocessing, and postprocessing; pure GPU forward-pass latency logged during validation was ~2.5 ms/image for `YOLO11n`.

| Model | Precision | Recall | mAP@50 | mAP@50-95 | Best Epoch (mAP@50-95) | End-to-End FPS (391 test imgs) | End-to-End Latency (ms/img) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `YOLOv8n` | 0.7714 | 0.6908 | 0.7287 | 0.4972 | 91 (0.4981) | 16.30 | 61.36 |
| `YOLOv8s` | **0.8065** | 0.7350 | 0.7763 | 0.5507 | 88 (0.5529) | **16.31** | **61.32** |
| `YOLO11n` | 0.7308 | 0.7153 | 0.7493 | 0.5150 | 88 (0.5163) | 13.65 | 73.25 |
| **`YOLO11s`** | 0.7892 | **0.7534** | **0.7891** | **0.5692** | 99 (**0.5698**) | 13.78 | 72.57 |

`YOLO11s` achieved the highest overall `mAP@50` (`0.7891`), `mAP@50-95` (`0.5692`), and `Recall` (`0.7534`), while `YOLOv8s` delivered the highest `Precision` (`0.8065`) and slightly faster single-image throughput (`16.31` vs `13.78` FPS).

## Training Curves and Error Analysis (`YOLO11s`)

![YOLO11s training and validation curves](results/charts/YOLO11s/results.png)

![YOLO11s normalized confusion matrix](results/charts/YOLO11s/confusion_matrix_normalized.png)

Findings from the normalized confusion matrix and qualitative error review (`notebooks/04_error_analysis.ipynb`):

- Distinct area-level defects reach high recall: `rutting` (0.92), `pothole` (0.87), `alligator cracking` (0.83), and `patching` (0.80).
- Cross-class confusion between damage types stays near zero (`<= 0.01`).
- Most remaining errors are false negatives against road background on thin linear cracks: `longitudinal cracking` (0.32 missed), `edge cracking` (0.28 missed), and `transverse cracking` (0.25 missed). Raising input resolution (`imgsz = 960` or `1280`) or adding tiled inference (SAHI) is the next step for narrow-crack recall.

## Repository Layout

```text
road-damage-detection/
├── app.py                                      # Streamlit comparison and inference app
├── requirements.txt
├── weights/
│   ├── YOLOv8n/best.pt
│   ├── YOLOv8s/best.pt
│   ├── YOLO11n/best.pt
│   └── YOLO11s/best.pt
├── results/
│   ├── comparison_results.csv                  # Unified accuracy + latency table
│   ├── comparison_results.xlsx
│   ├── training_summary.csv                    # Per-model best epoch & training time
│   └── charts/<MODEL>/                         # Confusion matrices, BoxPR/F1/P/R, results.png
├── notebooks/
│   ├── 01_train_yolo_local.ipynb               # Local RTX 4060 training & FPS benchmark
│   ├── 02_train_yolo11_colab.ipynb             # Roboflow download & Colab T4 training
│   ├── 03_prediction_examples.ipynb            # Test-set predictions & chart aggregation
│   └── 04_error_analysis.ipynb                 # Correct vs incorrect prediction review
└── report/
    ├── Road_Damage_Detection_Report.pdf        # Compiled final report
    ├── Road_Damage_Detection_Final_Report.tex  # LaTeX source
    └── figures/                                # Report charts, predictions, and UI screenshots
```

## Report

The full project report and LaTeX source are included in [`report/Road_Damage_Detection_Report.pdf`](report/Road_Damage_Detection_Report.pdf) and [`report/Road_Damage_Detection_Final_Report.tex`](report/Road_Damage_Detection_Final_Report.tex).

## Run the Streamlit App

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The app reads weights from `weights/<MODEL>/best.pt`, metrics from `results/comparison_results.csv`, and validation plots from `results/charts/<MODEL>/` relative to the repository root. You can switch between CPU and CUDA devices, adjust confidence threshold and image size (`320` to `960`), run detection on single images or MP4/AVI/MOV/MKV videos, and inspect all validation curves in the sidebar and tabs.
