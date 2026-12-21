"""OpenCV face detection/cropping + Part C FaceRecognizer inference helpers."""
from __future__ import annotations

import time
import cv2
import numpy as np

from src.api.schemas import BoundingBox, FaceResult
from src.evaluation.inference_interface import FaceRecognizer
from src.gallery.gallery_manager import GalleryManager


def load_face_detector() -> cv2.CascadeClassifier:
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Failed to load OpenCV Haar cascade from {cascade_path}")
    return detector


def detect_faces_bgr(
    frame_bgr: np.ndarray,
    detector: cv2.CascadeClassifier,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: tuple[int, int] = (40, 40),
) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    boxes = detector.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
    )
    if len(boxes) == 0:
        return []
    # Sort largest face first for consistent ordering
    return sorted(
        [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in boxes],
        key=lambda b: b[2] * b[3],
        reverse=True,
    )


def crop_face_rgb(frame_bgr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    h_img, w_img = frame_bgr.shape[:2]
    x, y, w, h = box
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(w_img, x + w)
    y2 = min(h_img, y + h)
    crop_bgr = frame_bgr[y1:y2, x1:x2]
    return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)


def recognize_frame_bgr(
    frame_bgr: np.ndarray,
    detector: cv2.CascadeClassifier,
    recognizer: FaceRecognizer,
    gallery: GalleryManager,
    detector_cfg: dict,
) -> tuple[list[FaceResult], float]:
    t0 = time.perf_counter()
    boxes = detect_faces_bgr(
        frame_bgr,
        detector=detector,
        scale_factor=float(detector_cfg.get("scale_factor", 1.1)),
        min_neighbors=int(detector_cfg.get("min_neighbors", 5)),
        min_size=tuple(detector_cfg.get("min_size", [40, 40])),
    )

    results: list[FaceResult] = []
    for box in boxes:
        rgb_crop = crop_face_rgb(frame_bgr, box)
        if rgb_crop.size == 0:
            continue
        match = recognizer.predict_crop(rgb_crop, gallery)
        matched = bool(match["matched"])
        results.append(
            FaceResult(
                box=BoundingBox(x=box[0], y=box[1], width=box[2], height=box[3]),
                identity=str(match["identity"]),
                distance=float(match["distance"]),
                matched=matched,
                match_status="matched" if matched else "unknown",
            )
        )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return results, latency_ms
