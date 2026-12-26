# Road Damage Detection (YOLOv8 & YOLO11)

Object detection benchmark and Streamlit inspection app for four types of road damage in street-level images and video. Four Ultralytics models (`YOLOv8n`, `YOLOv8s`, `YOLO11n`, and `YOLO11s`) were trained with the same settings on roads from four countries, then tested on a country none of them had seen. The app also turns a survey video into a list of distinct damages with timestamps and snapshots.

**Main finding:** `mAP@50` falls from about 0.60 on familiar countries to about 0.16 on the unseen one. These models are not ready to survey roads in a new region without local training data.

## Demo

![First 8 seconds of a road survey video with tracked potholes](docs/demo/road_survey.webp)

`YOLO11s` on a 30-second video filmed from a car. The preview shows the first 8 seconds, cropped above the dashboard. See the [full output video](docs/demo/road_survey.mp4) and the [damage list (CSV)](docs/demo/road_survey.csv).

| Damage | Distinct damages tracked | Highest confidence |
| :--- | ---: | ---: |
| Pothole | 18 | 0.71 |
| Alligator cracking | 1 | 0.61 |

Each damage keeps one ID across frames: pothole `42` appears in 54 frames and is counted once. The list is not complete. Many water-filled potholes in this video are not detected, and the count has not been compared with a manual one.

The app takes a photo or video and shows the marked result next to a summary (example photo from RDD2022, CC BY-SA 4.0):

![App showing a road photo with three detected cracks and a results panel](docs/demo/app.jpg)

## Dataset and Classes

[RDD2022](https://doi.org/10.6084/m9.figshare.21431547) by Arya et al., images licensed CC BY-SA 4.0. Four damage classes are used: `longitudinal cracking` (D00), `transverse cracking` (D10), `alligator cracking` (D20), and `pothole` (D40).

| Split | Countries | Images | Labeled damages |
| :--- | :--- | ---: | ---: |
| Train | Japan, India, United States, China (motorbike) | 17,228 | 35,113 |
| Validation | Same four countries, random 10% | 1,912 | 3,851 |
| **Test** | **Czech Republic only** | 2,829 | 1,745 |

RDD2022 contains many overlapping photos of the same street in shuffled order, so a random test split would hold near-copies of training photos. Holding out a whole country avoids this. The validation split is random and may have this overlap, so its scores are optimistic.

`notebooks/06_train_rdd2022.ipynb` downloads the data, builds the splits, trains, and tests. It runs on Colab or Kaggle and needs no API key.

## Training Configuration

- COCO-pretrained checkpoints, input `640 x 640`, batch size `16`, `30` epochs
- Optimizer: `AdamW` (`lr0 = 0.001`), cosine learning-rate schedule, automatic mixed precision, seed `0`
- Hardware: Google Colab and Kaggle GPUs, so training times are not comparable between models

## Benchmark Results

Czech test scores come from `results/comparison_results.csv`, with per-class scores in `results/per_class_test.csv`. Validation scores are from each model's best epoch in `results/training_summary.csv`.

| Model | Test precision | Test recall | Test mAP@50 | Test mAP@50-95 | Validation mAP@50 | Validation mAP@50-95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `YOLOv8n` | 0.2483 | 0.2363 | 0.1471 | 0.0520 | 0.5825 | 0.3017 |
| `YOLOv8s` | 0.2688 | 0.2517 | 0.1605 | 0.0567 | **0.6227** | **0.3233** |
| `YOLO11n` | 0.2476 | **0.2793** | 0.1574 | 0.0541 | 0.5790 | 0.3034 |
| `YOLO11s` | **0.2721** | 0.2461 | **0.1669** | **0.0568** | 0.6046 | 0.3178 |

`YOLO11s` and `YOLOv8s` are effectively tied on the test country, and each model was trained once. The choice of model matters far less than the change of country.

## Error Analysis (`YOLO11s`, Czech test split)

![YOLO11s normalized confusion matrix on the Czech test split](results/charts/YOLO11s/confusion_matrix_normalized.png)

At the default confidence threshold of 0.25:

- **Most damage is missed:** 1,402 of 1,745 labeled damages have no matching detection, against 383 false alarms.
- **Potholes are weakest:** 15 of 197 are found. Alligator cracking is strongest, with 51 of 161.
- **Damage types are seldom confused:** 56 cases, 42 of them longitudinal cracks called alligator cracking.
- **Loose boxes are not the main cause:** counting any detection that overlaps a label by at least 10%, whatever its class, still covers only 27% of damages.

In a sample of 12 Czech photos, many labeled cracks are faint and the windshield shows reflections. That may explain part of the gap, but it has not been measured.

## Earlier Dataset

The first version used seven classes from `baka-1ravj/road-damage-det` on Roboflow and scored up to 0.82 `mAP@50`. It was replaced because 335 of its 391 test images share a source file name with a training or validation image, and most images are collages that cannot be split cleanly. The check is in `notebooks/05_retrain_yolov8_and_test_eval.ipynb`, with scores in `results/test_leakage.csv`.

## Repository Layout

```text
road-damage-detection/
├── app.py                                      # Streamlit photo and video inspection app
├── video_analysis.py                           # Damage tracking and video report
├── docs/demo/                                  # Demo video, damage list, and app screenshot
├── tests/                                      # Tests for video damage counting
├── requirements.txt
├── weights/
│   ├── YOLOv8n/best.pt
│   ├── YOLOv8s/best.pt
│   ├── YOLO11n/best.pt
│   └── YOLO11s/best.pt
├── results/
│   ├── comparison_results.csv                  # Czech test scores
│   ├── comparison_results.xlsx
│   ├── per_class_test.csv                      # Czech test scores per class
│   ├── test_leakage.csv                        # Earlier dataset: scores by overlap
│   ├── training_summary.csv                    # Per-model best epoch & training time
│   └── charts/<MODEL>/                         # Confusion matrices, BoxPR/F1/P/R, results.png
├── notebooks/
│   ├── 01_train_yolo_local.ipynb               # Original local training (superseded by 06)
│   ├── 02_train_yolo11_colab.ipynb             # Roboflow download & Colab T4 training
│   ├── 03_prediction_examples.ipynb            # Test-set predictions & chart aggregation
│   ├── 04_error_analysis.ipynb                 # Original correct vs incorrect prediction review
│   ├── 05_retrain_yolov8_and_test_eval.ipynb   # Earlier dataset: retraining & leakage check
│   └── 06_train_rdd2022.ipynb                  # RDD2022 training & Czech test (current)
└── report/
    ├── Road_Damage_Detection_Report.pdf        # Compiled final report
    ├── Road_Damage_Detection_Final_Report.tex  # LaTeX source
    └── figures/                                # Report charts, predictions, and UI screenshots
```

## Report

The full project report and LaTeX source are included in [`report/Road_Damage_Detection_Report.pdf`](report/Road_Damage_Detection_Report.pdf) and [`report/Road_Damage_Detection_Final_Report.tex`](report/Road_Damage_Detection_Final_Report.tex).

The report describes the original experiment on the earlier dataset. Its scores come from the validation split, and the results above supersede them.

## Run the Streamlit App

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# NVIDIA GPU only, install CUDA PyTorch first:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
streamlit run app.py
```

Upload a road photo or video on the single page and the analysis starts by itself. The app runs `YOLO11s` from `weights/YOLO11s/best.pt` at a confidence threshold of `0.25`, on the GPU when one is available. To use another model or threshold, change `MODEL_NAME` or `CONFIDENCE` at the top of `app.py`.

- **Photo** (JPG, PNG, BMP, WebP): the marked photo and the number of damages of each type.
- **Video** (MP4, AVI, MOV, MKV): the marked video, plus a list of distinct damages with first and last appearance, confidence, and a snapshot of each. The video and the list (CSV) can be downloaded.

Each damage is tracked across video frames, so a pothole visible in 60 frames counts once. It has been run on real vehicle footage (see [Demo](#demo)), but the count has not been compared with a manual one. A damage that leaves the frame for a long time and returns may be counted twice.

### Tests

```bash
pip install pytest
python -m pytest tests
```
