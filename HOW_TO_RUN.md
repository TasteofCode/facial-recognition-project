# Execution & System Workflow Guide

Step-by-step instructions to set up a clean environment, run each pipeline stage, launch the web application, and trace the end-to-end data flow.

---

## 1. Environment Setup

Tested on Windows PowerShell with Python `3.14.0`.

```powershell
# Step 1: Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Step 2: Install required packages
pip install -r requirements.txt
```

---

## 2. Dataset Placement (Training & Testing Only)

- The web application runs directly using `artifacts/best_model.pt` and does **not** require the raw dataset.
- To re-run exploration, training, or evaluation scripts, extract `archive.zip` locally so identity folders sit at:

```text
data/raw/lfw-deepfunneled/lfw-deepfunneled/<identity>/<image>.jpg
```

---

## 3. Sequential Pipeline Commands

Run each stage in order from the repository root:

- **Step 1 — Verify Data Manifests, Mining & Loader (Part A):**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/verify_manifests.py tests/test_triplet_mining.py -v
.\.venv\Scripts\python.exe tests/test_triplet_dataset.py
```

- **Step 2 — Train Model & Compare Mining Strategies (Part B):**

```powershell
.\.venv\Scripts\python.exe scripts/train_model.py
```

- **Step 3 — Run Standalone Evaluation Script (Part C):**

```powershell
.\.venv\Scripts\python.exe scripts/test_saved_model.py
```

- **Step 4 — Run Complete Automated Test Suite (Parts A–F):**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/verify_manifests.py tests/test_triplet_mining.py tests/test_model.py tests/test_evaluation.py tests/test_api.py tests/test_integration.py -v
```

---

## 4. Launch the Web Application

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py
```

*(Alternative direct server command: `.\.venv\Scripts\uvicorn.exe src.api.main:app --host 127.0.0.1 --port 8000`)*

Open `http://127.0.0.1:8000` in your browser:

- **Image:** Choose an image -> **Recognize Image** -> view bounding boxes, identity/`Unknown`, and distance.
- **Video:** Choose a video -> select frame interval (`2`, `3`, or `4`) -> **Process Video** -> play for synced box overlays.
- **Webcam:** Select frame interval -> **Start Camera** for live recognition -> **Stop** to release the camera.
- **Enroll:** Enter an identity name + choose 1 or more clear face photos -> **Enroll Person** -> saved to `artifacts/gallery.json`.

---

## 5. End-to-End System Workflow (Frontend -> Backend)

```mermaid
flowchart TD
    subgraph Client["Web Frontend (frontend/ — HTML / CSS / JS / jQuery)"]
        UI["Workspace UI (Image | Video | Webcam | Enroll)"]
        State["Centralised FaceApp.state (idle / loading / ready / empty / error)"]
        Overlay["Proportional Box Renderer (object-fit: contain scaling)"]
        UI --> State
        State --> Overlay
    end

    subgraph Startup["FastAPI Startup Lifespan (src/api/main.py)"]
        Cfg["Load configs/model_config.json & runtime_config.json"]
        LoadModel["Load FaceRecognizer + artifacts/best_model.pt (eval mode)"]
        LoadDet["Load OpenCV Haar Cascade Detector + Warmup Pass"]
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
        Detect["OpenCV detectMultiScale + Quality Gate -> RGB crop"]
        Preproc["Resize 128x128 bilinear -> float32 CHW [0,1]"]
        Embed["FaceEmbeddingNet -> 128-D L2-normalised vector"]
        Match{"GalleryManager.match()\nmin ||q - centroid||_2^2 <= 0.2731?"}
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
