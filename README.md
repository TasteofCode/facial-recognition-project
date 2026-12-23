# Facial Recognition System

An end-to-end facial recognition system built from scratch using PyTorch, OpenCV, FastAPI, and an HTML/CSS/JS/jQuery web interface. No pretrained face-recognition weights are used.

---

## 1. Objective

- Train a custom Siamese/Triplet CNN from scratch on the LFW DeepFunneled dataset.
- Learn a compact `128`-D L2-normalised face embedding where same-person pairs are close and different-person pairs are separated.
- Evaluate verification and open-set identification in a standalone script with zero training code.
- Serve real-time face detection, recognition, and enrollment through a FastAPI backend and a custom web UI.

---

## 2. Dataset & Splitting (Part A)

- **Source:** LFW DeepFunneled (`13,233` images, `5,749` identities, original size `250x250` RGB).
- **Identity Filtering:** `4,069` single-image identities are excluded from triplet training and saved in `data/manifests/single_image_identities.txt`.
- **Identity-Disjoint Split (`seed = 42`):** Remaining `1,680` multi-image identities are divided with zero identity overlap:
  - Training: `1,177` identities
  - Validation: `253` identities
  - Testing: `250` unseen identities
- **Preprocessing:** Resize to `128x128` RGB, `float32` CHW layout, scaled to `[0.0, 1.0]` (no channel mean/std normalisation).
- **Triplet Sampling & Mining (`src/data/`):** Custom `LFWTripletDataset` and `DataLoader` supporting `easy`, `semi-hard`, and `hard` triplet mining.

---

## 3. Model & Training (Part B)

- **Architecture (`src/model/embedding_network.py`):** `FaceEmbeddingNet` (`9,361,184` parameters, `35.7 MiB` checkpoint):
  - Compact CNN backbone (`3 -> 32 -> 64 -> 128 -> 256` channels)
  - `AdaptiveAvgPool2d((6, 6))` -> `9216 -> 960 -> 128` projection head
  - L2-normalised `128`-D embedding output
- **Loss Function (`src/model/triplet_loss.py`):** `CustomTripletLoss` using squared Euclidean distance and `margin = 0.4`.
- **Training Setup (`src/training/train.py`):**
  - `12` epochs with `semi-hard` mining (selected after controlled `easy` vs `semi-hard` vs `hard` comparison)
  - Optimizer: `Adam` (`lr = 0.001`, `weight_decay = 0.0001`) with `CosineAnnealingLR`
  - Training-only augmentation: random horizontal flip (`p = 0.5`)
- **Best Checkpoint:** Epoch `11` (`ValLoss = 0.3394`, `ValAUC = 0.7175`), saved at `artifacts/best_model.pt` with metadata in `configs/model_config.json`.

---

## 4. Independent Evaluation (Part C)

- **Standalone Script (`src/evaluation/test_model.py`):** Loads `artifacts/best_model.pt` in `eval()` mode with zero training or optimiser code.
- **Validation Calibration (`1,000` balanced pairs):**
  - Frozen verification threshold: `1.2645` (validation accuracy `0.6880`)
  - Frozen open-set identification threshold: `0.2731` (validation balanced accuracy `0.5833`)
- **Unseen Test Verification (`1,000` pairs: `500` genuine, `500` impostor):**
  - Accuracy: `0.7030`
  - ROC AUC: `0.7495`
  - Confusion matrix: `TN = 348`, `FP = 152`, `FN = 145`, `TP = 355`
- **Unseen Test Open-Set Identification (`150` enrolled, `100` unknown):**
  - Representation: L2-normalised class centroids
  - Known accuracy: `0.0467`, Unknown rejection rate: `0.1900`, Overall accuracy: `0.1040`
- **Generated Reports:** Saved under `reports/results/` and `reports/figures/` (mining comparison, training curves, ROC curve, distance histograms, PCA embedding projection, verification and identification examples).

---

## 5. Backend & Web Interface (Parts D & E)

- **FastAPI Backend (`src/api/`):**
  - Loads `FaceRecognizer`, `artifacts/best_model.pt`, OpenCV Haar cascade detector, and `artifacts/gallery.json` once at startup (with a warmup pass).
  - Applies multi-angle Haar detection, Laplacian blur/brightness quality gates, and EMA box smoothing across video/webcam frames.
  - Supports configurable `inference_interval` (`2`, `3`, or `4`) for video and webcam streams.
  - Persists enrolled identity centroids to `artifacts/gallery.json`.
- **Web Frontend (`frontend/`):**
  - Custom dark-themed HTML/CSS/JS/jQuery client (no heavy frontend frameworks).
  - Four dedicated modes: **Image**, **Video**, **Webcam**, and **Enroll**.
  - Displays proportional bounding-box overlays, live detected-faces queue, and enrolled gallery management.

---

## 6. Repository Structure

```text
facial-recognition-project/
├── README.md                 # Project report overview
├── HOW_TO_RUN.md             # Setup steps, commands, and workflow diagram
├── requirements.txt          # Python dependencies
├── .gitignore                # Excludes .venv, raw dataset, caches, local captures
├── configs/                  # data_config.json, model_config.json, runtime_config.json
├── data/manifests/           # Train, validation, test, and singleton identity lists
├── src/
│   ├── data/                 # Dataset loader and triplet mining
│   ├── model/                # FaceEmbeddingNet and CustomTripletLoss
│   ├── training/             # Mining comparison and training loop
│   ├── evaluation/           # Standalone evaluator and FaceRecognizer
│   ├── gallery/              # Centroid GalleryManager with JSON persistence
│   └── api/                  # FastAPI routes, schemas, and OpenCV inference
├── frontend/                 # HTML, CSS, SVG logo/favicon, and JS/jQuery modules
├── scripts/                  # CLI entry points (exploration, train, test, demo)
├── artifacts/best_model.pt   # Saved model weights (35.7 MiB)
├── reports/                  # Evaluation JSONs and PNG figures
└── tests/                    # Unit, API, and integration tests
```

---

## 7. Quick Start

For full environment setup, dataset placement, pipeline commands, and the system workflow diagram, see [HOW_TO_RUN.md](HOW_TO_RUN.md).

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py
```

Open `http://127.0.0.1:8000` in your browser.
