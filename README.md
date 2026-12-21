# Facial Recognition System (LFW + PyTorch + FastAPI)

End-to-end facial recognition system built on LFW DeepFunneled using a custom PyTorch Siamese/Triplet CNN (`FaceEmbeddingNet`), custom triplet loss, a standalone evaluation script, a FastAPI backend, and an HTML/JS/jQuery/CSS web frontend. No pretrained face-recognition models are used.

## Pipeline Overview

- **Data & Splits (`src/data/`, `data/manifests/`):** `13,233` images across `5,749` identities (`250x250` RGB). `4,069` single-image identities are excluded from triplet training; the `1,680` multi-image identities are split by identity (`seed = 42`) into `1,177` train, `253` validation, and `250` test. Images are resized to `128x128` RGB and scaled to `[0, 1]`.
- **Model & Loss (`src/model/`, `src/training/`):** `FaceEmbeddingNet` (`9,037,376` params, 4-stage `ResidualFaceBlock` CNN → `128`-D L2-normalised embeddings). Trained from scratch with `CustomTripletLoss` (`margin = 0.4`, squared Euclidean distance), `CosineAnnealingLR`, and `semi-hard` mining (`10` epochs). Best checkpoint saved at epoch 10 (`artifacts/best_model.pt`, `34.5 MB`).
- **Independent Testing (`src/evaluation/`, `scripts/test_saved_model.py`):** Loads saved weights with zero training code. Calibrates thresholds on validation identities (`1.3775` verification, `0.2519` gallery `Unknown` rejection) and evaluates once on unseen test identities.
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
├── artifacts/best_model.pt   # saved model checkpoint (34.5 MB)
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

- **Validation (Epoch 10):** `ValLoss = 0.4103`, `ValAUC = 0.6818`
- **Test Verification (`1,000` unseen pairs, threshold `1.3775`):** Accuracy `0.6510`, ROC AUC `0.6853` (`TN=339, FP=161, FN=188, TP=312`)
- **Test Open-Set Identification (`150` enrolled + `100` unknown, threshold `0.2519`):** Known accuracy `0.0400`, Unknown rejection `0.4500`, Overall `0.2040`
