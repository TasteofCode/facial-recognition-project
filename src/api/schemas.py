"""Typed Pydantic request/response schemas for the Part D FastAPI service."""
from __future__ import annotations

from pydantic import BaseModel


class BoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class FaceResult(BaseModel):
    box: BoundingBox
    identity: str
    distance: float
    matched: bool
    match_status: str  # "matched" or "unknown"


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    distance_metric: str
    threshold: float
    inference_interval: int
    gallery_count: int


class ImageRecognitionResponse(BaseModel):
    width: int
    height: int
    face_count: int
    faces: list[FaceResult]
    latency_ms: float
    distance_metric: str
    threshold: float
    message: str


class VideoFrameResult(BaseModel):
    frame_index: int
    timestamp_sec: float
    inferred: bool
    stale_reused: bool
    faces: list[FaceResult]


class VideoRecognitionResponse(BaseModel):
    width: int
    height: int
    fps_source: float
    total_frames: int
    inference_interval: int
    processed_frames: int
    avg_latency_ms: float
    effective_fps: float
    distance_metric: str
    threshold: float
    timeline: list[VideoFrameResult]
    summary_identities: list[str]


class WebcamFrameResponse(BaseModel):
    width: int
    height: int
    frame_index: int
    inferred: bool
    stale_reused: bool
    face_count: int
    faces: list[FaceResult]
    latency_ms: float
    distance_metric: str
    threshold: float


class EnrolResponse(BaseModel):
    status: str
    identity: str
    samples_added: int
    total_samples: int
    message: str


class GalleryItem(BaseModel):
    identity: str
    sample_count: int


class GalleryListResponse(BaseModel):
    identities: list[GalleryItem]
    total_identities: int


class DeleteIdentityResponse(BaseModel):
    status: str
    identity: str
    message: str
