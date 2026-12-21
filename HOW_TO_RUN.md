# How to Run the Project

## 1. Environment Setup (from scratch)

Tested on Windows PowerShell with Python 3.14.0.

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
```

## 2. Dataset Setup (Required only for Training / Testing)

Extract `archive.zip` locally so identity folders sit at:

```text
data/raw/lfw-deepfunneled/lfw-deepfunneled/<identity>/<image>.jpg
```

*(Note: `data/raw/` is git-ignored. The web app itself runs using `artifacts/best_model.pt` without needing the dataset.)*

## 3. Run Pipeline & Tests

```powershell
# Verify Part A manifests, mining, and dataset loader
.\.venv\Scripts\python.exe -m pytest tests/verify_manifests.py tests/test_triplet_mining.py -v
.\.venv\Scripts\python.exe tests/test_triplet_dataset.py

# Train model + run easy/semi-hard/hard mining comparison (Part B)
.\.venv\Scripts\python.exe scripts/train_model.py

# Run standalone evaluation script (Part C)
.\.venv\Scripts\python.exe scripts/test_saved_model.py

# Run full test suite (Parts A-F)
.\.venv\Scripts\python.exe -m pytest tests/verify_manifests.py tests/test_triplet_mining.py tests/test_model.py tests/test_evaluation.py tests/test_api.py tests/test_integration.py -v
```

## 4. Start the Web Application

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py
```
*(Or: `.\.venv\Scripts\uvicorn.exe src.api.main:app --host 127.0.0.1 --port 8000`)*

Open `http://127.0.0.1:8000` in your browser:
- **Image:** Upload a photo → **Recognize Image** → view boxes, identity/`Unknown`, and distance.
- **Video:** Upload a video → pick frame interval (`2`, `3`, or `4`) → **Process Video** → play video for synced overlays and FPS/latency.
- **Webcam:** Pick frame interval → **Start Camera** → **Stop** to release camera tracks.
- **Enrol:** Enter identity name + select face image(s) → **Enrol Identity** → persisted to `artifacts/gallery.json`.

---

## 5. End-to-End System Workflow (Frontend → Backend)

```mermaid
flowchart TD
    subgraph Client["Web Frontend (frontend/ — HTML / CSS / JS / jQuery)"]
        UI["Workspace UI (Image | Video | Webcam | Enrol)"]
        State["Centralised FaceApp.state (idle / loading / ready / empty / error)"]
        Overlay["Proportional Box Renderer (object-fit: contain scaling)"]
        UI --> State
        State --> Overlay
    end

    subgraph Startup["FastAPI Startup Lifespan (src/api/main.py)"]
        Cfg["Load configs/model_config.json & runtime_config.json"]
        LoadModel["Load FaceRecognizer + artifacts/best_model.pt (eval mode)"]
        LoadDet["Load OpenCV Haar Cascade Detector"]
        LoadGal["Load GalleryManager from artifacts/gallery.json"]
        Cfg --> LoadModel --> LoadDet --> LoadGal
    end

    subgraph API["FastAPI Endpoints (src/api/)"]
        Health["GET /api/health"]
        ImgEP["POST /api/recognize/image"]
        VidEP["POST /api/recognize/video?inference_interval=2|3|4"]
        CamEP["POST /api/recognize/webcam (frame_index, session_id)"]
        EnrolEP["POST /api/enrol (identity, files[])"]
        GalEP["GET /api/gallery & DELETE /api/gallery/{identity}"]
    end

    subgraph Inference["Inference & Matching Pipeline"]
        Skip{"Frame Skip Check\n(frame_index % interval == 0)"}
        Reuse["Reuse cached boxes for current interval\n(inferred=false, stale_reused=true)"]
        Detect["OpenCV detectMultiScale -> BGR to RGB crop"]
        Preproc["Resize 128x128 bilinear -> float32 CHW [0,1]"]
        Embed["FaceEmbeddingNet -> 128-D L2-normalised vector"]
        Match{"GalleryManager.match()\nmin ||q - centroid||_2^2 <= 0.4000?"}
        Known["Return matched identity + distance"]
        Unknown["Return 'Unknown' + distance"]
        Persist["Update centroid & save artifacts/gallery.json"]
    end

    UI -->|"AJAX / FormData"| API
    Startup -.->|"app.state"| API

    ImgEP --> Detect
    VidEP --> Skip
    CamEP --> Skip
    Skip -->|"No (intermediate frame)"| Reuse --> Overlay
    Skip -->|"Yes"| Detect
    Detect --> Preproc --> Embed

    Embed -->|"Recognition"| Match
    Match -->|"Yes"| Known --> Overlay
    Match -->|"No"| Unknown --> Overlay

    EnrolEP --> Detect
    Embed -->|"Enrolment"| Persist --> GalEP
    GalEP -->|"JSON"| UI
```
