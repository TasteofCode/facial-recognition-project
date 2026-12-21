"""OpenCV face detection/cropping + Part C FaceRecognizer inference helpers.

Supports multi-orientation face detection (0, 90, 180, 270 degrees + frontal
and profile cascades + optional eye-based tilt alignment) while mapping
bounding boxes back to original-frame coordinates and returning upright crops.
"""
from __future__ import annotations

import math
import time
import cv2
import numpy as np

from src.api.schemas import BoundingBox, FaceResult
from src.evaluation.inference_interface import FaceRecognizer
from src.gallery.gallery_manager import GalleryManager


def load_face_detector() -> dict[str, cv2.CascadeClassifier]:
    base = cv2.data.haarcascades
    frontal = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
    profile = cv2.CascadeClassifier(base + "haarcascade_profileface.xml")
    eye = cv2.CascadeClassifier(base + "haarcascade_eye.xml")
    if frontal.empty():
        raise RuntimeError(f"Failed to load OpenCV frontal cascade from {base}")
    return {
        "frontal": frontal,
        "profile": profile if not profile.empty() else frontal,
        "eye": eye,
    }


def _get_detector_dict(detector) -> dict[str, cv2.CascadeClassifier]:
    if isinstance(detector, dict):
        return detector
    return {"frontal": detector, "profile": detector, "eye": None}


def _rotate_frame(frame: np.ndarray, angle: int) -> np.ndarray:
    if angle == 0:
        return frame
    if angle == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported angle: {angle}")


def _map_box_to_original(
    box: tuple[int, int, int, int],
    angle: int,
    orig_w: int,
    orig_h: int,
) -> tuple[int, int, int, int]:
    x, y, w, h = box
    if angle == 0:
        return x, y, w, h
    if angle == 90:
        # Rotated 90 CW: (xr, yr) -> orig (yr, orig_h - xr - w)
        return y, max(0, orig_h - (x + w)), h, w
    if angle == 180:
        return max(0, orig_w - (x + w)), max(0, orig_h - (y + h)), w, h
    if angle == 270:
        # Rotated 90 CCW: (xr, yr) -> orig (orig_w - yr - h, xr)
        return max(0, orig_w - (y + h)), x, h, w
    return x, y, w, h


def _detect_in_single_orientation(
    frame_bgr: np.ndarray,
    detectors: dict[str, cv2.CascadeClassifier],
    scale_factor: float,
    min_neighbors: int,
    min_size: tuple[int, int],
) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    boxes = detectors["frontal"].detectMultiScale(
        gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=min_size
    )
    if len(boxes) > 0:
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in boxes]

    # Fallback to profile face (right-facing and horizontally flipped left-facing)
    profile_det = detectors.get("profile")
    if profile_det is not None:
        p_boxes = profile_det.detectMultiScale(
            gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=min_size
        )
        if len(p_boxes) > 0:
            return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in p_boxes]

        w_img = gray.shape[1]
        flipped = cv2.flip(gray, 1)
        f_boxes = profile_det.detectMultiScale(
            flipped, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=min_size
        )
        if len(f_boxes) > 0:
            return [
                (int(w_img - (x + w)), int(y), int(w), int(h))
                for (x, y, w, h) in f_boxes
            ]

    return []


def _align_crop_by_eyes(
    crop_bgr: np.ndarray, eye_detector: cv2.CascadeClassifier | None
) -> np.ndarray:
    if eye_detector is None or eye_detector.empty() or crop_bgr.size == 0:
        return crop_bgr
    h, w = crop_bgr.shape[:2]
    upper_gray = cv2.cvtColor(crop_bgr[: max(1, int(h * 0.65)), :], cv2.COLOR_BGR2GRAY)
    eyes = eye_detector.detectMultiScale(
        upper_gray, scaleFactor=1.1, minNeighbors=4, minSize=(12, 12)
    )
    if len(eyes) < 2:
        return crop_bgr

    # Pick two largest eye detections, sort left-to-right
    top_two = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
    top_two.sort(key=lambda e: e[0])
    (x1, y1, w1, h1), (x2, y2, w2, h2) = top_two
    c1 = (x1 + w1 / 2.0, y1 + h1 / 2.0)
    c2 = (x2 + w2 / 2.0, y2 + h2 / 2.0)
    dx = c2[0] - c1[0]
    dy = c2[1] - c1[1]
    if dx <= 1.0:
        return crop_bgr

    angle_deg = math.degrees(math.atan2(dy, dx))
    if abs(angle_deg) < 2.0 or abs(angle_deg) > 35.0:
        return crop_bgr

    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        crop_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def detect_faces_with_upright_crops(
    frame_bgr: np.ndarray,
    detector,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: tuple[int, int] = (40, 40),
) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """Detect faces across 0/90/180/270 deg orientations and return (orig_box, upright_rgb_crop)."""
    detectors = _get_detector_dict(detector)
    orig_h, orig_w = frame_bgr.shape[:2]

    for angle in (0, 90, 270, 180):
        rotated = _rotate_frame(frame_bgr, angle)
        rot_boxes = _detect_in_single_orientation(
            rotated, detectors, scale_factor, min_neighbors, min_size
        )
        if not rot_boxes:
            continue

        rot_boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        rh, rw = rotated.shape[:2]
        outputs: list[tuple[tuple[int, int, int, int], np.ndarray]] = []

        for rbox in rot_boxes:
            rx, ry, rbw, rbh = rbox
            # Slight 12% padding to better match LFW DeepFunneled face framing
            pad_x = int(rbw * 0.12)
            pad_y = int(rbh * 0.12)
            x1 = max(0, rx - pad_x)
            y1 = max(0, ry - pad_y)
            x2 = min(rw, rx + rbw + pad_x)
            y2 = min(rh, ry + rbh + pad_y)
            crop_bgr = rotated[y1:y2, x1:x2]
            if crop_bgr.size == 0:
                continue
            aligned_bgr = _align_crop_by_eyes(crop_bgr, detectors.get("eye"))
            rgb_crop = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
            orig_box = _map_box_to_original(rbox, angle, orig_w, orig_h)
            outputs.append((orig_box, rgb_crop))

        if outputs:
            return outputs

    return []


def detect_faces_bgr(
    frame_bgr: np.ndarray,
    detector,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: tuple[int, int] = (40, 40),
) -> list[tuple[int, int, int, int]]:
    return [
        box
        for box, _ in detect_faces_with_upright_crops(
            frame_bgr, detector, scale_factor, min_neighbors, min_size
        )
    ]


def crop_face_rgb(frame_bgr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    h_img, w_img = frame_bgr.shape[:2]
    x, y, w, h = box
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(w_img, x + w)
    y2 = min(h_img, y + h)
    crop_bgr = frame_bgr[y1:y2, x1:x2]
    return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)


def is_crop_usable(
    rgb_crop: np.ndarray,
    min_laplacian_var: float = 40.0,
    min_brightness: float = 25.0,
    max_brightness: float = 240.0,
) -> tuple[bool, str]:
    """Reject severely blurry or under/overexposed face crops before inference."""
    if rgb_crop.size == 0:
        return False, "Empty face crop."
    gray = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2GRAY)
    brightness = float(gray.mean())
    if brightness < min_brightness:
        return False, "Face crop is too dark."
    if brightness > max_brightness:
        return False, "Face crop is overexposed."
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < min_laplacian_var:
        return False, "Face crop is too blurry."
    return True, "ok"


def _box_iou(a: BoundingBox, b: BoundingBox) -> float:
    ax1, ay1, ax2, ay2 = a.x, a.y, a.x + a.width, a.y + a.height
    bx1, by1, bx2, by2 = b.x, b.y, b.x + b.width, b.y + b.height
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = (a.width * a.height) + (b.width * b.height) - inter
    return inter / max(union, 1)


def smooth_faces_ema(
    new_faces: list[FaceResult],
    prev_faces: list[FaceResult] | None,
    alpha: float = 0.6,
    iou_threshold: float = 0.4,
) -> list[FaceResult]:
    """Apply EMA smoothing (0.6*new + 0.4*prev) when consecutive boxes overlap (IoU > 0.4)."""
    if not prev_faces or not new_faces:
        return new_faces

    smoothed: list[FaceResult] = []
    for face in new_faces:
        best_prev = None
        best_iou = iou_threshold
        for p in prev_faces:
            iou = _box_iou(face.box, p.box)
            if iou > best_iou:
                best_iou = iou
                best_prev = p

        if best_prev is None:
            smoothed.append(face)
        else:
            b = face.box
            pb = best_prev.box
            smoothed.append(
                FaceResult(
                    box=BoundingBox(
                        x=round(alpha * b.x + (1.0 - alpha) * pb.x),
                        y=round(alpha * b.y + (1.0 - alpha) * pb.y),
                        width=round(alpha * b.width + (1.0 - alpha) * pb.width),
                        height=round(alpha * b.height + (1.0 - alpha) * pb.height),
                    ),
                    identity=face.identity,
                    distance=face.distance,
                    matched=face.matched,
                    match_status=face.match_status,
                )
            )
    return smoothed


def recognize_frame_bgr(
    frame_bgr: np.ndarray,
    detector,
    recognizer: FaceRecognizer,
    gallery: GalleryManager,
    detector_cfg: dict,
    prev_faces: list[FaceResult] | None = None,
    apply_quality_gate: bool = True,
) -> tuple[list[FaceResult], float]:
    t0 = time.perf_counter()
    detections = detect_faces_with_upright_crops(
        frame_bgr,
        detector=detector,
        scale_factor=float(detector_cfg.get("scale_factor", 1.1)),
        min_neighbors=int(detector_cfg.get("min_neighbors", 5)),
        min_size=tuple(detector_cfg.get("min_size", [40, 40])),
    )

    results: list[FaceResult] = []
    for orig_box, rgb_crop in detections:
        if apply_quality_gate:
            usable, _ = is_crop_usable(rgb_crop)
            if not usable:
                continue
        match = recognizer.predict_crop(rgb_crop, gallery)
        matched = bool(match["matched"])
        results.append(
            FaceResult(
                box=BoundingBox(
                    x=orig_box[0],
                    y=orig_box[1],
                    width=orig_box[2],
                    height=orig_box[3],
                ),
                identity=str(match["identity"]),
                distance=float(match["distance"]),
                matched=matched,
                match_status="matched" if matched else "unknown",
            )
        )

    if prev_faces:
        results = smooth_faces_ema(results, prev_faces)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return results, latency_ms
