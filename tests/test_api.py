"""Integration tests for Part D FastAPI backend."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from src.api.main import create_app


@pytest.fixture()
def isolated_app_root(tmp_path: Path):
    """Create an isolated project root sharing real model/weights but temp gallery."""
    real_root = Path(__file__).resolve().parents[1]
    (tmp_path / "configs").mkdir()
    (tmp_path / "artifacts").mkdir()

    model_cfg = json.loads((real_root / "configs" / "model_config.json").read_text(encoding="utf-8"))
    model_cfg["checkpoint_path"] = str((real_root / "artifacts" / "best_model.pt").resolve())
    (tmp_path / "configs" / "model_config.json").write_text(
        json.dumps(model_cfg, indent=2), encoding="utf-8"
    )

    runtime_cfg = json.loads((real_root / "configs" / "runtime_config.json").read_text(encoding="utf-8"))
    runtime_cfg["gallery_path"] = str((tmp_path / "artifacts" / "gallery.json").resolve())
    (tmp_path / "configs" / "runtime_config.json").write_text(
        json.dumps(runtime_cfg, indent=2), encoding="utf-8"
    )
    return tmp_path, real_root


def _find_sample_face_image(real_root: Path) -> bytes:
    lfw_root = real_root / "data" / "raw" / "lfw-deepfunneled" / "lfw-deepfunneled"
    for p in sorted(lfw_root.glob("*/*.jpg"))[:50]:
        data = p.read_bytes()
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        boxes = det.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        if len(boxes) > 0:
            return data
    pytest.skip("No detectable face image found in sample LFW subset.")


def test_health_and_no_face_image(isolated_app_root):
    tmp_root, _ = isolated_app_root
    app = create_app(project_root=tmp_root)
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["model_loaded"] is True
        assert body["inference_interval"] == 3
        assert body["distance_metric"] == "squared_euclidean"

        # Blank image -> 0 faces
        blank = np.zeros((160, 160, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", blank)
        r_img = client.post(
            "/api/recognize/image",
            files={"file": ("blank.jpg", buf.tobytes(), "image/jpeg")},
        )
        assert r_img.status_code == 200
        assert r_img.json()["face_count"] == 0
        assert r_img.json()["message"] == "No face detected."


def test_enrol_recognize_and_restart_persistence(isolated_app_root):
    tmp_root, real_root = isolated_app_root
    face_bytes = _find_sample_face_image(real_root)

    # First server lifecycle: enrol and recognize
    app1 = create_app(project_root=tmp_root)
    with TestClient(app1) as client:
        # Before enrolment -> Unknown
        r_before = client.post(
            "/api/recognize/image",
            files={"file": ("face.jpg", face_bytes, "image/jpeg")},
        )
        assert r_before.status_code == 200
        assert r_before.json()["face_count"] >= 1
        assert r_before.json()["faces"][0]["identity"] == "Unknown"

        # Enrol
        r_enrol = client.post(
            "/api/enrol",
            data={"identity": "Demo_Student"},
            files=[("files", ("sample.jpg", face_bytes, "image/jpeg"))],
        )
        assert r_enrol.status_code == 200
        assert r_enrol.json()["samples_added"] == 1

        r_gal = client.get("/api/gallery")
        assert r_gal.status_code == 200
        assert r_gal.json()["total_identities"] == 1
        assert r_gal.json()["identities"][0]["identity"] == "Demo_Student"

    # Second server lifecycle (simulates restart): gallery persists and matches
    app2 = create_app(project_root=tmp_root)
    with TestClient(app2) as client2:
        r_gal2 = client2.get("/api/gallery")
        assert r_gal2.status_code == 200
        assert r_gal2.json()["total_identities"] == 1

        r_after = client2.post(
            "/api/recognize/image",
            files={"file": ("face.jpg", face_bytes, "image/jpeg")},
        )
        assert r_after.status_code == 200
        assert r_after.json()["faces"][0]["identity"] == "Demo_Student"
        assert r_after.json()["faces"][0]["matched"] is True


def test_video_frame_skipping_and_webcam_interval(isolated_app_root, tmp_path):
    tmp_root, real_root = isolated_app_root
    face_bytes = _find_sample_face_image(real_root)
    arr = np.frombuffer(face_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    h, w = frame.shape[:2]

    video_path = tmp_path / "test_clip.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    for _ in range(6):
        writer.write(frame)
    writer.release()

    app = create_app(project_root=tmp_root)
    with TestClient(app) as client:
        r_vid = client.post(
            "/api/recognize/video?inference_interval=2",
            files={"file": ("test_clip.avi", video_path.read_bytes(), "video/x-msvideo")},
        )
        assert r_vid.status_code == 200
        vbody = r_vid.json()
        assert vbody["total_frames"] == 6
        assert vbody["inference_interval"] == 2
        assert vbody["processed_frames"] == 3  # frames 0, 2, 4
        assert vbody["timeline"][0]["inferred"] is True
        assert vbody["timeline"][1]["inferred"] is False

        # Webcam frame 0 -> inferred=True; frame 1 (interval=3) -> inferred=False, stale_reused=True
        r_w0 = client.post(
            "/api/recognize/webcam",
            data={"frame_index": "0", "session_id": "s1", "inference_interval": "3"},
            files={"file": ("f0.jpg", face_bytes, "image/jpeg")},
        )
        assert r_w0.status_code == 200
        assert r_w0.json()["inferred"] is True

        r_w1 = client.post(
            "/api/recognize/webcam",
            data={"frame_index": "1", "session_id": "s1", "inference_interval": "3"},
            files={"file": ("f1.jpg", face_bytes, "image/jpeg")},
        )
        assert r_w1.status_code == 200
        assert r_w1.json()["inferred"] is False
        assert r_w1.json()["stale_reused"] is True

        # Invalid interval -> 422
        r_bad = client.post(
            "/api/recognize/webcam",
            data={"frame_index": "0", "session_id": "s1", "inference_interval": "5"},
            files={"file": ("f0.jpg", face_bytes, "image/jpeg")},
        )
        assert r_bad.status_code == 422


def test_frontend_served_and_stack_compliant(isolated_app_root):
    tmp_root, real_root = isolated_app_root
    # Copy frontend into tmp_root to verify StaticFiles mount
    import shutil
    shutil.copytree(real_root / "frontend", tmp_root / "frontend")

    app = create_app(project_root=tmp_root)
    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "Facial Recognition" in r_root.text
        for prohibited in ("react", "vue", "angular", "streamlit", "gradio"):
            assert prohibited not in r_root.text.lower()

        r_css = client.get("/css/app.css")
        assert r_css.status_code == 200
        r_js = client.get("/js/app.js")
        assert r_js.status_code == 200


def test_rotated_face_detection_and_crop(isolated_app_root):
    tmp_root, real_root = isolated_app_root
    face_bytes = _find_sample_face_image(real_root)
    arr = np.frombuffer(face_bytes, dtype=np.uint8)
    upright = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    rotated_90 = cv2.rotate(upright, cv2.ROTATE_90_CLOCKWISE)
    _, rot_buf = cv2.imencode(".jpg", rotated_90)

    app = create_app(project_root=tmp_root)
    with TestClient(app) as client:
        r_rot = client.post(
            "/api/recognize/image",
            files={"file": ("rotated_90.jpg", rot_buf.tobytes(), "image/jpeg")},
        )
        assert r_rot.status_code == 200
        assert r_rot.json()["face_count"] >= 1


def test_blur_brightness_gate_and_ema_smoothing():
    from src.api.inference import is_crop_usable, smooth_faces_ema
    from src.api.schemas import BoundingBox, FaceResult

    # Uniform dark crop -> rejected
    dark = np.full((80, 80, 3), 10, dtype=np.uint8)
    ok_dark, _ = is_crop_usable(dark)
    assert ok_dark is False

    # Uniform flat/blurry crop -> rejected
    flat = np.full((80, 80, 3), 128, dtype=np.uint8)
    ok_flat, _ = is_crop_usable(flat)
    assert ok_flat is False

    # Sharp textured crop -> accepted
    sharp = np.full((80, 80, 3), 120, dtype=np.uint8)
    sharp[::4, ::4] = 220
    ok_sharp, _ = is_crop_usable(sharp)
    assert ok_sharp is True

    # EMA smoothing: 0.6*new + 0.4*prev when IoU > 0.4
    prev = [
        FaceResult(
            box=BoundingBox(x=100, y=100, width=100, height=100),
            identity="Alice", distance=0.2, matched=True, match_status="matched",
        )
    ]
    curr = [
        FaceResult(
            box=BoundingBox(x=110, y=110, width=100, height=100),
            identity="Alice", distance=0.2, matched=True, match_status="matched",
        )
    ]
    smoothed = smooth_faces_ema(curr, prev, alpha=0.6, iou_threshold=0.4)
    assert smoothed[0].box.x == 106
    assert smoothed[0].box.y == 106
