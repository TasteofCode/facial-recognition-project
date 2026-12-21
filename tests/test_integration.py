"""Clean-start end-to-end integration test for Part F (live uvicorn process + restart persistence)."""
from pathlib import Path
import subprocess
import sys
import time

import httpx2
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_demo import check_required_artefacts


def _wait_for_health(base_url: str, timeout_sec: float = 20.0) -> dict:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            r = httpx2.get(f"{base_url}/api/health", timeout=2.0)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(0.4)
    raise TimeoutError(f"Server at {base_url} did not become healthy within {timeout_sec}s.")


def test_clean_start_and_restart_persistence():
    check_required_artefacts(ROOT)
    backup_face = ROOT / "artifacts" / "demo_backup" / "demo_face.jpg"
    backup_video = ROOT / "artifacts" / "demo_backup" / "demo_clip.mp4"
    if not backup_face.exists() or not backup_video.exists():
        pytest.skip("Backup demo media not generated.")

    port = 8011
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        sys.executable, "-m", "uvicorn",
        "src.api.main:app", "--host", "127.0.0.1", "--port", str(port),
    ]

    # Start 1: Health, Frontend, Image Unknown, Video, Enrol
    proc1 = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        health = _wait_for_health(base_url)
        assert health["model_loaded"] is True

        r_ui = httpx2.get(f"{base_url}/", timeout=5.0)
        assert r_ui.status_code == 200
        assert "Facial Recognition" in r_ui.text

        face_bytes = backup_face.read_bytes()
        r_img = httpx2.post(
            f"{base_url}/api/recognize/image",
            files={"file": ("demo_face.jpg", face_bytes, "image/jpeg")},
            timeout=10.0,
        )
        assert r_img.status_code == 200
        assert r_img.json()["face_count"] >= 1

        r_vid = httpx2.post(
            f"{base_url}/api/recognize/video?inference_interval=3",
            files={"file": ("demo_clip.mp4", backup_video.read_bytes(), "video/mp4")},
            timeout=20.0,
        )
        assert r_vid.status_code == 200
        assert r_vid.json()["inference_interval"] == 3
        assert r_vid.json()["total_frames"] == 15
        assert r_vid.json()["processed_frames"] == 5

        r_enrol = httpx2.post(
            f"{base_url}/api/enrol",
            data={"identity": "Integration_Test_User"},
            files=[("files", ("demo_face.jpg", face_bytes, "image/jpeg"))],
            timeout=10.0,
        )
        assert r_enrol.status_code == 200
        assert r_enrol.json()["samples_added"] >= 1
    finally:
        proc1.terminate()
        proc1.wait(timeout=10)

    # Start 2: Confirm gallery persistence across restart, then clean up
    proc2 = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _wait_for_health(base_url)
        r_gal = httpx2.get(f"{base_url}/api/gallery", timeout=5.0)
        assert r_gal.status_code == 200
        names = [item["identity"] for item in r_gal.json()["identities"]]
        assert "Integration_Test_User" in names

        r_match = httpx2.post(
            f"{base_url}/api/recognize/image",
            files={"file": ("demo_face.jpg", backup_face.read_bytes(), "image/jpeg")},
            timeout=10.0,
        )
        assert r_match.status_code == 200
        assert r_match.json()["faces"][0]["identity"] == "Integration_Test_User"
        assert r_match.json()["faces"][0]["matched"] is True

        r_del = httpx2.delete(f"{base_url}/api/gallery/Integration_Test_User", timeout=5.0)
        assert r_del.status_code == 200
    finally:
        proc2.terminate()
        proc2.wait(timeout=10)
