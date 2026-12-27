# Facial Recognition System — Project Report

An end-to-end facial recognition system trained from scratch on the LFW DeepFunneled dataset using PyTorch, OpenCV, FastAPI, and an HTML/CSS/JS/jQuery web client. No pretrained face-recognition weights are used anywhere in the pipeline.

---

## 1. How the System Works

- **Face Detection & Quality Gate:** OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`, with multi-angle fallback) locates face bounding boxes and crops the face region. A Laplacian blur and brightness gate filters out unusable frames, and EMA box smoothing stabilizes boxes across video/webcam frames.
- **Preprocessing:** Each cropped face is converted to RGB, resized to `128x128` (bilinear), and scaled to `float32` in `[0.0, 1.0]` (`CHW` layout).
- **Embedding Extraction:** `FaceEmbeddingNet` (`9,361,184` parameters, `3 -> 32 -> 64 -> 128 -> 256` CNN + `9216 -> 960 -> 128` head) maps the face to a `128`-D L2-normalised embedding vector.
- **Matching & Unknown Rejection:** Queries are compared against enrolled L2-normalised identity centroids in `artifacts/gallery.json` using squared Euclidean distance. If the closest distance is `<= 0.2731`, the identity is returned; otherwise, the face is labelled `Unknown`.
- **Reproducibility:** All splits, seeds (`random_seed = 42`), preprocessing rules, thresholds, and runtime intervals are read from `configs/data_config.json`, `configs/model_config.json`, and `configs/runtime_config.json`.

---

## 2. Phase-Wise Implementation & Terminal Results

### Part A — Data Exploration & Triplet Preparation
- **Agenda:** Inspect LFW DeepFunneled class imbalance, filter single-image identities, build identity-disjoint train/validation/test manifests, and verify the custom `LFWTripletDataset` and triplet mining (`easy`, `semi-hard`, `hard`).
- **Run:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_exploration.py
  .\.venv\Scripts\python.exe -m pytest tests/verify_manifests.py tests/test_triplet_mining.py -v
  .\.venv\Scripts\python.exe tests/test_triplet_dataset.py
  ```
- **Terminal Output:**
  - `LFW Exploration Complete: 13233 images | 5749 identities | Singletons=4069 | Eligible=1680 | Bad=0`
  - Identity-disjoint manifests (`1,177` train / `253` validation / `250` test) and triplet mining boundary checks pass (`3 passed`).
- **Outputs:** `reports/exploration_report.json` and `reports/figures/` (`images_per_identity.png`, `identity_count_bands.png`, `sample_image_grid.png`).

### Part B — Siamese CNN, Custom Triplet Loss & Training
- **Agenda:** Implement `FaceEmbeddingNet` and `CustomTripletLoss` (`margin = 0.4`, squared Euclidean distance), compare `easy` vs `semi-hard` vs `hard` mining, train with validation monitoring, and save the best checkpoint.
- **Run:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/train_model.py
  .\.venv\Scripts\python.exe -m pytest tests/test_model.py -v
  ```
- **Terminal / Measured Output:**
  - `semi-hard` mining selected for stable active-triplet training (`12` epochs, `Adam lr=0.001`, `CosineAnnealingLR`).
  - Best checkpoint saved at Epoch `11`: `ValLoss = 0.3394`, `ValAUC = 0.7175` (`artifacts/best_model.pt`, `35.7 MiB`).
  - Model unit tests pass (`5 passed`).
- **Outputs:** `artifacts/best_model.pt`, `configs/model_config.json`, `reports/results/part_b_summary.json`, `reports/figures/part_b_mining_comparison.png`, `reports/figures/part_b_training_curves.png`.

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

### Part D — FastAPI Inference & Gallery Backend
- **Agenda:** Load the frozen Part B/C bundle once at startup, detect/crop faces with OpenCV, support configurable `inference_interval` (`2`, `3`, `4`), and persist enrolled centroids in `artifacts/gallery.json`.
- **Endpoints (`src/api/main.py`):** `GET /api/health`, `POST /api/recognize/image`, `POST /api/recognize/video`, `POST /api/recognize/webcam`, `POST /api/enrol`, `GET /api/gallery`, `DELETE /api/gallery/{identity}`.
- **Run & Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests/test_api.py -v
  ```
- **Terminal Output:** API, frame-skipping, rotated crop, blur/brightness gate, and persistence checks pass (`6 passed`).

### Part E — Web Frontend Client
- **Agenda:** Build a thin HTML/CSS/JS/jQuery client against the frozen API contract with centralised state (`FaceApp.state`), proportional bounding-box overlays, a live detected-faces queue, and four modes (`Image`, `Video`, `Webcam`, `Enroll`).
- **Verified Behavior:** Real backend recognition across Image/Video/Webcam, `Unknown` handling, live gallery updates, camera release on stop, and concise error popups.

### Part F — Clean-Start Integration & Full Verification
- **Agenda:** Verify clean-start boot from `README.md` / `HOW_TO_RUN.md`, confirm gallery restart persistence, and pass the complete end-to-end test suite.
- **Run Application:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_demo.py
  ```
  *(Serves app and API at `http://127.0.0.1:8000`.)*
- **Run Full Test Suite:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests/verify_manifests.py tests/test_triplet_mining.py tests/test_model.py tests/test_evaluation.py tests/test_api.py tests/test_integration.py -v
  ```
- **Terminal Output:** `19 passed` across Parts A–F (`verify_manifests`, `test_triplet_mining`, `test_model`, `test_evaluation`, `test_api`, `test_integration`).

---

## 3. Repository Structure

```text
facial-recognition-project/
├── README.md                 # Project report (Parts A–F overview and results)
├── HOW_TO_RUN.md             # Environment setup, commands, and workflow diagram
├── requirements.txt          # Python dependencies
├── .gitignore                # Excludes .venv, raw dataset, caches, local captures
├── configs/                  # data_config.json, model_config.json, runtime_config.json
├── data/manifests/           # Train, validation, test, and singleton identity lists
├── src/                      # data/, model/, training/, evaluation/, gallery/, api/
├── frontend/                 # index.html, favicon.svg, css/app.css, js/*.js
├── scripts/                  # run_exploration.py, train_model.py, test_saved_model.py, run_demo.py
├── artifacts/best_model.pt   # Saved model checkpoint (35.7 MiB)
├── reports/                  # JSON summaries and PNG figures
└── tests/                    # Unit, API, and integration tests
```

See [HOW_TO_RUN.md](HOW_TO_RUN.md) for `.venv` setup, dataset placement, and the end-to-end system workflow diagram.
