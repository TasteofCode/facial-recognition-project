# Facial Recognition System (LFW + PyTorch + FastAPI)

End-to-end facial recognition system built on LFW DeepFunneled using a custom PyTorch Siamese/Triplet CNN (`FaceEmbeddingNet`), custom triplet loss, a standalone evaluation script, a FastAPI backend, and an HTML/JS/jQuery/CSS web frontend. No pretrained face-recognition models are used.

## Pipeline Overview

- **Data & Splits (`src/data/`, `data/manifests/`):** `13,233` images across `5,749` identities (`250x250` RGB). `4,069` single-image identities are excluded from triplet training; the `1,680` multi-image identities are split by identity (`seed = 42`) into `1,177` train, `253` validation, and `250` test. Images are resized to `128x128` RGB and scaled to `[0, 1]`.
- **Model & Loss (`src/model/`, `src/training/`):** `FaceEmbeddingNet` (`9,361,184` params, `3->32->64->128->256` CNN + `9216->960->128` projection head producing L2-normalised `128`-D embeddings). Trained from scratch with `CustomTripletLoss` (`margin = 0.4`, squared Euclidean distance), `CosineAnnealingLR`, and `semi-hard` mining (`12` epochs). Best checkpoint saved at epoch 11 (`artifacts/best_model.pt`, `35.7 MiB`).
- **Independent Testing (`src/evaluation/`, `scripts/test_saved_model.py`):** Loads saved weights with zero training code. Calibrates thresholds on validation identities (`1.2645` verification, `0.2731` gallery `Unknown` rejection) and evaluates once on unseen test identities.
- **Serving & UI (`src/api/`, `frontend/`):** FastAPI loads the model, OpenCV Haar cascade detector, and JSON gallery (`artifacts/gallery.json`) once at startup. Video/webcam modes run inference every `2nd`, `3rd`, or `4th` frame.

## Project Structure

```text
facial-recognition-project/
├── README.md
├── HOW_TO_RUN.md             # Setup, run commands, and system workflow diagram
├── requirements.txt
├── .gitignore
├── configs/                  # data_config.json, model_config.json, runtime_config.json
├── data/manifests/           # train / val / test / singleton identity lists
├── src/
│   ├── data/                 # LFWTripletDataset and triplet mining
│   ├── model/                # FaceEmbeddingNet and CustomTripletLoss
│   ├── training/             # mining comparison and training loop
│   ├── evaluation/           # standalone evaluation and FaceRecognizer
│   ├── gallery/              # centroid gallery and JSON persistence
│   └── api/                  # FastAPI endpoints and OpenCV detection/cropping
├── frontend/                 # HTML, CSS, JS/jQuery client
├── scripts/                  # train_model.py, test_saved_model.py, run_demo.py
├── artifacts/best_model.pt   # saved model checkpoint (35.7 MiB)
├── reports/                  # figures/ and results/
└── tests/                    # unit, API, and integration tests
```

## Quick Start

See [HOW_TO_RUN.md](HOW_TO_RUN.md) for full `.venv` setup, dataset placement, training/testing commands, and the end-to-end system workflow diagram.

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py
```
Open `http://127.0.0.1:8000` in your browser.

## Measured Results

- **Validation (Epoch 11):** `ValLoss = 0.3394`, `ValAUC = 0.7175`
- **Test Verification (`1,000` unseen pairs, threshold `1.2645`):** Accuracy `0.7030`, ROC AUC `0.7495` (`TN=348, FP=152, FN=145, TP=355`)
- **Test Open-Set Identification (`150` enrolled + `100` unknown, threshold `0.2731`):** Known accuracy `0.0467`, Unknown rejection `0.1900`, Overall `0.1040`
