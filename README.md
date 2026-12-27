# Facial Recognition System — Project Report

**GitHub Repository:** https://github.com/TasteofCode/facial-recognition-project

## 1. Project Summary

An end-to-end facial recognition system trained from scratch on the LFW DeepFunneled dataset using PyTorch, OpenCV, FastAPI, and an HTML/CSS/JS/jQuery web client. No pretrained face-recognition weights are used anywhere in the pipeline.

### How the System Works
- **Face Detection & Quality Gate:** OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`, with multi-angle fallback) locates face bounding boxes and crops the face region. A Laplacian blur and brightness gate filters out unusable frames, and EMA box smoothing stabilizes boxes across video/webcam frames.
- **Preprocessing:** Each cropped face is converted to RGB, resized to `128x128` (bilinear), and scaled to `float32` in `[0.0, 1.0]` (`CHW` layout, no channel mean/std normalisation).
- **Embedding Extraction:** `FaceEmbeddingNet` (`9,361,184` parameters, `3 -> 32 -> 64 -> 128 -> 256` CNN + `9216 -> 960 -> 128` projection head) maps the face to a `128`-D L2-normalised embedding vector.
- **Matching & Unknown Rejection:** Queries are compared against enrolled L2-normalised identity centroids in `artifacts/gallery.json` using squared Euclidean distance. If the closest distance is `<= 0.2731`, the identity is returned; otherwise, the face is labelled `Unknown`.
- **Reproducibility:** All splits, seeds (`random_seed = 42`), preprocessing rules, thresholds, and runtime intervals are read from `configs/data_config.json`, `configs/model_config.json`, and `configs/runtime_config.json`.

---

## 2. Folder Structure

```text
facial-recognition-project/
├── README.md                 # Project report (summary, setup, train, test, run, results)
├── HOW_TO_RUN.md             # Detailed execution steps and end-to-end workflow diagram
├── requirements.txt          # Python dependencies
├── .gitignore                # Excludes .venv, raw dataset (data/raw/), caches, local captures
├── configs/                  # data_config.json, model_config.json, runtime_config.json
├── data/manifests/           # Train (1,177), validation (253), test (250), and singleton (4,069) lists
├── src/
│   ├── data/                 # LFWTripletDataset and triplet mining (easy / semi-hard / hard)
│   ├── model/                # FaceEmbeddingNet and CustomTripletLoss
│   ├── training/             # Controlled mining comparison and training loop
│   ├── evaluation/           # Standalone evaluator (zero training code) and FaceRecognizer
│   ├── gallery/              # Centroid GalleryManager with JSON persistence
│   └── api/                  # FastAPI routes, schemas, and OpenCV inference
├── frontend/                 # index.html, favicon.svg, css/app.css, js/*.js
├── scripts/                  # run_exploration.py, train_model.py, test_saved_model.py, run_demo.py
├── artifacts/best_model.pt   # Saved model checkpoint (35.7 MiB, included directly in repo)
├── reports/                  # JSON summaries and PNG figures
└── tests/                    # Unit, API, and integration tests
```

---

## 3. How to Install

Tested on Windows PowerShell with Python `3.14.0`:

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install Python dependencies
pip install -r requirements.txt
```

- **Dataset Placement (only required to re-run Part A/B/C training or evaluation):** Extract `archive.zip` locally so identity folders sit at `data/raw/lfw-deepfunneled/lfw-deepfunneled/<identity>/<image>.jpg`. The raw dataset (`data/raw/`) is excluded from Git and submission archives.
- **Pre-saved Weights:** The web application runs directly using `artifacts/best_model.pt` (`35.7 MiB`, stored directly in the repository).

---

## 4. How to Train

### Part A — Data Exploration & Triplet Preparation
- **Agenda:** Inspect LFW DeepFunneled class imbalance, filter single-image identities, build identity-disjoint train/validation/test manifests, and verify `LFWTripletDataset` and triplet mining (`easy`, `semi-hard`, `hard`).
```powershell
.\.venv\Scripts\python.exe scripts/run_exploration.py
.\.venv\Scripts\python.exe -m pytest tests/verify_manifests.py tests/test_triplet_mining.py -v
.\.venv\Scripts\python.exe tests/test_triplet_dataset.py
```

### Part B — Siamese CNN, Custom Triplet Loss & Training
- **Agenda:** Train `FaceEmbeddingNet` from scratch with `CustomTripletLoss` (`margin = 0.4`, squared Euclidean distance), compare `easy` vs `semi-hard` vs `hard` mining, monitor validation loss/AUC, and save the best checkpoint.
```powershell
.\.venv\Scripts\python.exe scripts/train_model.py
```
- **Training Setup:** `12` epochs, `semi-hard` mining, `Adam` (`lr = 0.001`, `weight_decay = 0.0001`), `CosineAnnealingLR`, and training-only random horizontal flip (`p = 0.5`).

---

## 5. How to Test

### Part C — Standalone Evaluation & Threshold Calibration
- **Agenda:** Evaluate saved weights in an independent script with zero training code, freeze verification and open-set identification thresholds on validation identities, and test once on unseen test identities.
- **Run:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/test_saved_model.py
  .\.venv\Scripts\python.exe -m pytest tests/test_evaluation.py -v
  ```
- **Terminal Output:**
  ```text
  === Part C Evaluation Complete ===
  Frozen Threshold (Val): Verif=1.2645 (Val Acc=0.6880) | Ident=0.2731 (Val BalAcc=0.5833)
  Test Verification:      Acc = 0.7030 | ROC AUC = 0.7495 | CM(TN=348, FP=152, FN=145, TP=355)
  Test Identification:    Known Acc = 0.0467 | Unknown Rej = 0.1900 | Overall = 0.1040
  ```
  - Evaluation guard tests pass (`4 passed`).
- **Outputs:** `reports/results/part_c_results.json` and `reports/figures/` (`part_c_roc_curve.png`, `part_c_distance_histograms.png`, `part_c_embedding_projection.png`, `part_c_verification_examples.png`, `part_c_identification_examples.png`).

### Automated Test Suite (Parts A–F)
```powershell
# Individual module tests
.\.venv\Scripts\python.exe -m pytest tests/test_model.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_evaluation.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_api.py -v

# Full end-to-end suite (all 19 tests)
.\.venv\Scripts\python.exe -m pytest tests/verify_manifests.py tests/test_triplet_mining.py tests/test_model.py tests/test_evaluation.py tests/test_api.py tests/test_integration.py -v
```

---

## 6. How to Run the App

### Part D & E — FastAPI Backend & Web Frontend
```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py
```
Open `http://127.0.0.1:8000` in your browser.

- **Backend Endpoints (`src/api/main.py`):** `GET /api/health`, `POST /api/recognize/image`, `POST /api/recognize/video`, `POST /api/recognize/webcam`, `POST /api/enrol`, `GET /api/gallery`, `DELETE /api/gallery/{identity}`.
- **Frontend Modes (`frontend/`):** **Image**, **Video** (selectable `2`, `3`, `4` frame interval), **Webcam** (live capture + clean camera release on stop), and **Enroll** (persists identity centroids to `artifacts/gallery.json`), with proportional bounding-box overlays, live detected-faces queue, and concise error popups.

---

## 7. Results

### Part A — Data Exploration & Splits
- `LFW Exploration Complete: 13233 images | 5749 identities | Singletons=4069 | Eligible=1680 | Bad=0`
- Identity-disjoint split (`seed = 42`): `1,177` train / `253` validation / `250` test identities (`3` manifest & mining tests passed).
- **Outputs:** `reports/exploration_report.json` and `reports/figures/` (`images_per_identity.png`, `identity_count_bands.png`, `sample_image_grid.png`).

### Part B — Training & Mining Comparison
- Best checkpoint selected at Epoch `11`: `ValLoss = 0.3394`, `ValAUC = 0.7175` (`artifacts/best_model.pt`, `35.7 MiB`).
- **Outputs:** `artifacts/best_model.pt`, `configs/model_config.json`, `reports/results/part_b_summary.json`, `reports/figures/part_b_mining_comparison.png`, `reports/figures/part_b_training_curves.png`.

### Part C — Independent Test Evaluation
```text
=== Part C Evaluation Complete ===
Frozen Threshold (Val): Verif=1.2645 (Val Acc=0.6880) | Ident=0.2731 (Val BalAcc=0.5833)
Test Verification:      Acc = 0.7030 | ROC AUC = 0.7495 | CM(TN=348, FP=152, FN=145, TP=355)
Test Identification:    Known Acc = 0.0467 | Unknown Rej = 0.1900 | Overall = 0.1040
```
- **Outputs:** `reports/results/part_c_results.json` and `reports/figures/` (`part_c_roc_curve.png`, `part_c_distance_histograms.png`, `part_c_embedding_projection.png`, `part_c_verification_examples.png`, `part_c_identification_examples.png`).

### Parts D, E & F — Integration & Full Verification
- **Full Pytest Suite:** `19 passed` (`verify_manifests`, `test_triplet_mining`, `test_model`, `test_evaluation`, `test_api`, `test_integration`), verifying API contracts, frame skipping, rotated-face cropping, blur/brightness gates, EMA smoothing, frontend stack compliance, and gallery restart persistence.

See [HOW_TO_RUN.md](HOW_TO_RUN.md) for the end-to-end system workflow diagram.