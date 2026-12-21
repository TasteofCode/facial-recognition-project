"""FastAPI application for Part D facial recognition service."""
from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import tempfile
import time

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import torch

from src.api.inference import (
    detect_faces_with_upright_crops,
    is_crop_usable,
    load_face_detector,
    recognize_frame_bgr,
)
from src.api.schemas import (
    DeleteIdentityResponse,
    EnrolResponse,
    GalleryItem,
    GalleryListResponse,
    HealthResponse,
    ImageRecognitionResponse,
    VideoFrameResult,
    VideoRecognitionResponse,
    WebcamFrameResponse,
)
from src.evaluation.inference_interface import FaceRecognizer
from src.gallery.gallery_manager import GalleryManager

logger = logging.getLogger("facial_recognition_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Required configuration missing: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def create_app(project_root: Path | None = None) -> FastAPI:
    root = project_root or PROJECT_ROOT

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            model_cfg_path = root / "configs" / "model_config.json"
            runtime_cfg_path = root / "configs" / "runtime_config.json"

            runtime_cfg = _load_json(runtime_cfg_path)
            recognizer = FaceRecognizer(config_path=model_cfg_path, project_root=root)

            threshold = recognizer.config.get("identification_threshold")
            if threshold is None:
                threshold = recognizer.config.get("verification_threshold")
            if threshold is None:
                raise ValueError("No frozen threshold found in model_config.json.")

            interval = int(runtime_cfg.get("inference_interval", 3))
            allowed_intervals = set(runtime_cfg.get("allowed_inference_intervals", [2, 3, 4]))
            if interval not in allowed_intervals:
                raise ValueError(f"inference_interval must be one of {sorted(allowed_intervals)}.")

            gallery_rel = runtime_cfg.get("gallery_path", "artifacts/gallery.json")
            gallery_path = (root / gallery_rel) if not Path(gallery_rel).is_absolute() else Path(gallery_rel)
            if gallery_path.exists():
                gallery = GalleryManager.load(gallery_path, threshold=float(threshold))
            else:
                gallery = GalleryManager(
                    threshold=float(threshold),
                    distance_metric=recognizer.distance_metric,
                )

            detector = load_face_detector()

            # Startup warmup pass to eliminate cold-start latency on first request
            w_in, h_in = recognizer.image_size
            recognizer.embed_tensor(torch.zeros(1, 3, h_in, w_in))
            logger.info("Warmup inference complete.")

            app.state.project_root = root
            app.state.runtime_cfg = runtime_cfg
            app.state.recognizer = recognizer
            app.state.gallery = gallery
            app.state.gallery_path = gallery_path
            app.state.detector = detector
            app.state.threshold = float(threshold)
            app.state.inference_interval = interval
            app.state.webcam_cache = {}
            logger.info(
                "Startup complete | device=%s | threshold=%.4f | interval=%d | gallery=%d",
                recognizer.device,
                float(threshold),
                interval,
                len(gallery.list_identities()),
            )
        except Exception as exc:
            logger.exception("Failed to initialize application state on startup.")
            raise RuntimeError("Server startup failed due to invalid model or configuration.") from exc

        yield

    app = FastAPI(title="LFW Facial Recognition API", version="1.0.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception):
        logger.exception("Unhandled server error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal processing error occurred."},
        )

    def _validate_upload_size(data: bytes, max_mb: int) -> None:
        if len(data) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(data) > max_mb * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds the {max_mb} MB upload limit.",
            )

    def _decode_image_bytes(data: bytes) -> np.ndarray:
        arr = np.frombuffer(data, dtype=np.uint8)
        frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")
        return frame_bgr

    def _resolve_interval(request_interval: int | None) -> int:
        allowed = set(app.state.runtime_cfg.get("allowed_inference_intervals", [2, 3, 4]))
        if request_interval is None:
            return int(app.state.inference_interval)
        if request_interval not in allowed:
            raise HTTPException(
                status_code=422,
                detail=f"inference_interval must be one of {sorted(allowed)}.",
            )
        return int(request_interval)

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=hasattr(app.state, "recognizer"),
            distance_metric=app.state.recognizer.distance_metric,
            threshold=app.state.threshold,
            inference_interval=app.state.inference_interval,
            gallery_count=len(app.state.gallery.list_identities()),
        )

    @app.post("/api/recognize/image", response_model=ImageRecognitionResponse)
    async def recognize_image(file: UploadFile = File(...)) -> ImageRecognitionResponse:
        ext = Path(file.filename or "").suffix.lower()
        allowed_ext = set(app.state.runtime_cfg.get("allowed_image_extensions", []))
        if ext and ext not in allowed_ext:
            raise HTTPException(status_code=400, detail="Unsupported image format.")

        data = await file.read()
        _validate_upload_size(data, int(app.state.runtime_cfg.get("max_upload_mb", 50)))
        frame_bgr = _decode_image_bytes(data)

        faces, latency_ms = recognize_frame_bgr(
            frame_bgr=frame_bgr,
            detector=app.state.detector,
            recognizer=app.state.recognizer,
            gallery=app.state.gallery,
            detector_cfg=app.state.runtime_cfg.get("detector", {}),
        )
        h, w = frame_bgr.shape[:2]
        msg = "Face recognition complete." if faces else "No face detected."
        return ImageRecognitionResponse(
            width=w,
            height=h,
            face_count=len(faces),
            faces=faces,
            latency_ms=latency_ms,
            distance_metric=app.state.recognizer.distance_metric,
            threshold=app.state.threshold,
            message=msg,
        )

    @app.post("/api/recognize/video", response_model=VideoRecognitionResponse)
    async def recognize_video(
        file: UploadFile = File(...),
        inference_interval: int | None = Query(default=None),
    ) -> VideoRecognitionResponse:
        interval = _resolve_interval(inference_interval)
        ext = Path(file.filename or "").suffix.lower()
        allowed_ext = set(app.state.runtime_cfg.get("allowed_video_extensions", []))
        if ext not in allowed_ext:
            raise HTTPException(status_code=400, detail="Unsupported video format.")

        data = await file.read()
        _validate_upload_size(data, int(app.state.runtime_cfg.get("max_upload_mb", 50)))

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(data)
                tmp_path = Path(tmp.name)

            cap = cv2.VideoCapture(str(tmp_path))
            if not cap.isOpened():
                raise HTTPException(status_code=400, detail="Unable to open video file.")

            fps_source = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if fps_source <= 0:
                fps_source = 25.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            timeline: list[VideoFrameResult] = []
            latencies: list[float] = []
            last_faces = []
            frame_idx = 0
            t_total_start = time.perf_counter()

            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if width == 0 or height == 0:
                    height, width = frame_bgr.shape[:2]

                if frame_idx % interval == 0:
                    faces, lat_ms = recognize_frame_bgr(
                        frame_bgr=frame_bgr,
                        detector=app.state.detector,
                        recognizer=app.state.recognizer,
                        gallery=app.state.gallery,
                        detector_cfg=app.state.runtime_cfg.get("detector", {}),
                        prev_faces=last_faces,
                    )
                    latencies.append(lat_ms)
                    last_faces = faces
                    timeline.append(
                        VideoFrameResult(
                            frame_index=frame_idx,
                            timestamp_sec=round(frame_idx / fps_source, 3),
                            inferred=True,
                            stale_reused=False,
                            faces=faces,
                        )
                    )
                else:
                    timeline.append(
                        VideoFrameResult(
                            frame_index=frame_idx,
                            timestamp_sec=round(frame_idx / fps_source, 3),
                            inferred=False,
                            stale_reused=bool(last_faces),
                            faces=last_faces,
                        )
                    )
                frame_idx += 1

            cap.release()
            if frame_idx == 0:
                raise HTTPException(status_code=400, detail="Video contains no readable frames.")

            total_elapsed = max(time.perf_counter() - t_total_start, 1e-6)
            avg_lat = round(sum(latencies) / max(len(latencies), 1), 2)
            effective_fps = round(frame_idx / total_elapsed, 2)
            seen_names = sorted({
                f.identity for item in timeline for f in item.faces
            })

            return VideoRecognitionResponse(
                width=width,
                height=height,
                fps_source=round(fps_source, 2),
                total_frames=frame_idx,
                inference_interval=interval,
                processed_frames=len(latencies),
                avg_latency_ms=avg_lat,
                effective_fps=effective_fps,
                distance_metric=app.state.recognizer.distance_metric,
                threshold=app.state.threshold,
                timeline=timeline,
                summary_identities=seen_names,
            )
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    @app.post("/api/recognize/webcam", response_model=WebcamFrameResponse)
    async def recognize_webcam_frame(
        file: UploadFile = File(...),
        frame_index: int = Form(0),
        session_id: str = Form("default"),
        inference_interval: int | None = Form(None),
    ) -> WebcamFrameResponse:
        interval = _resolve_interval(inference_interval)
        data = await file.read()
        _validate_upload_size(data, int(app.state.runtime_cfg.get("max_upload_mb", 50)))
        frame_bgr = _decode_image_bytes(data)
        h, w = frame_bgr.shape[:2]

        cache = app.state.webcam_cache.get(session_id)
        is_inference_frame = (frame_index % interval == 0) or (cache is None)
        if not is_inference_frame and cache is not None:
            age = frame_index - int(cache["frame_index"])
            if 0 < age < interval:
                return WebcamFrameResponse(
                    width=w,
                    height=h,
                    frame_index=frame_index,
                    inferred=False,
                    stale_reused=True,
                    face_count=len(cache["faces"]),
                    faces=cache["faces"],
                    latency_ms=0.0,
                    distance_metric=app.state.recognizer.distance_metric,
                    threshold=app.state.threshold,
                )

        prev_faces = cache["faces"] if cache is not None else None
        faces, latency_ms = recognize_frame_bgr(
            frame_bgr=frame_bgr,
            detector=app.state.detector,
            recognizer=app.state.recognizer,
            gallery=app.state.gallery,
            detector_cfg=app.state.runtime_cfg.get("detector", {}),
            prev_faces=prev_faces,
        )
        if faces:
            app.state.webcam_cache[session_id] = {"frame_index": frame_index, "faces": faces}
        else:
            app.state.webcam_cache.pop(session_id, None)

        return WebcamFrameResponse(
            width=w,
            height=h,
            frame_index=frame_index,
            inferred=True,
            stale_reused=False,
            face_count=len(faces),
            faces=faces,
            latency_ms=latency_ms,
            distance_metric=app.state.recognizer.distance_metric,
            threshold=app.state.threshold,
        )

    @app.post("/api/enrol", response_model=EnrolResponse)
    async def enrol_identity(
        identity: str = Form(...),
        files: list[UploadFile] = File(...),
    ) -> EnrolResponse:
        clean_name = identity.strip()
        if not clean_name:
            raise HTTPException(status_code=422, detail="Identity name must not be empty.")
        if not files:
            raise HTTPException(status_code=422, detail="At least one face image is required.")

        detector_cfg = app.state.runtime_cfg.get("detector", {})
        allowed_ext = set(app.state.runtime_cfg.get("allowed_image_extensions", []))
        max_mb = int(app.state.runtime_cfg.get("max_upload_mb", 50))
        embeddings = []

        for upload in files:
            ext = Path(upload.filename or "").suffix.lower()
            if ext and ext not in allowed_ext:
                raise HTTPException(status_code=400, detail="Unsupported image format in enrolment.")
            data = await upload.read()
            _validate_upload_size(data, max_mb)
            frame_bgr = _decode_image_bytes(data)

            detections = detect_faces_with_upright_crops(
                frame_bgr,
                detector=app.state.detector,
                scale_factor=float(detector_cfg.get("scale_factor", 1.1)),
                min_neighbors=int(detector_cfg.get("min_neighbors", 5)),
                min_size=tuple(detector_cfg.get("min_size", [40, 40])),
            )
            if not detections:
                continue
            _, rgb_crop = detections[0]
            usable, reason = is_crop_usable(rgb_crop)
            if not usable:
                logger.info("Skipped low-quality enrolment sample: %s", reason)
                continue
            tensor = app.state.recognizer.preprocess_rgb_array(rgb_crop)
            emb = app.state.recognizer.embed_tensor(tensor).squeeze(0)
            embeddings.append(emb)

        if not embeddings:
            raise HTTPException(
                status_code=422,
                detail="No usable face detected in the provided sample(s).",
            )

        total_samples = app.state.gallery.enrol(clean_name, embeddings)
        app.state.gallery.save(app.state.gallery_path)

        return EnrolResponse(
            status="enrolled",
            identity=clean_name,
            samples_added=len(embeddings),
            total_samples=total_samples,
            message=f"Enrolled '{clean_name}' with {len(embeddings)} sample(s).",
        )

    @app.get("/api/gallery", response_model=GalleryListResponse)
    def get_gallery() -> GalleryListResponse:
        items = [GalleryItem(**item) for item in app.state.gallery.list_identities()]
        return GalleryListResponse(identities=items, total_identities=len(items))

    @app.delete("/api/gallery/{identity}", response_model=DeleteIdentityResponse)
    def delete_gallery_identity(identity: str) -> DeleteIdentityResponse:
        removed = app.state.gallery.remove(identity)
        if not removed:
            raise HTTPException(status_code=404, detail="Identity not found in gallery.")
        app.state.gallery.save(app.state.gallery_path)
        return DeleteIdentityResponse(
            status="deleted",
            identity=identity,
            message=f"Removed '{identity}' from gallery.",
        )

    frontend_dir = root / "frontend"
    if (frontend_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app


app = create_app()
