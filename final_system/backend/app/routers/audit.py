"""Audit API router: ingest detections and publish RabbitMQ alerts."""
from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from final_system.shared.schemas import BoundingBox, Detection

router = APIRouter(prefix="/api/v1/audit", tags=["audit"])


class DetectionPayload(BaseModel):
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    track_id: int | None = None


class FrameAuditRequest(BaseModel):
    room_id: str
    timestamp: float
    detections: list[DetectionPayload]
    snapshot_url: str | None = None


@router.post("/frame")
def audit_frame(payload: FrameAuditRequest, request: Request) -> dict[str, object]:
    pipeline = request.app.state.pipeline
    detections = [
        Detection(
            label=d.label,
            bbox=BoundingBox(d.x1, d.y1, d.x2, d.y2),
            confidence=d.confidence,
            track_id=d.track_id,
        )
        for d in payload.detections
    ]
    decision, published = pipeline.process_detections(
        room_id=payload.room_id,
        timestamp=payload.timestamp,
        detections=detections,
        snapshot_url=payload.snapshot_url,
    )
    return {
        "room_id": decision.room_id,
        "raw_level": decision.raw_level.value,
        "smoothed_level": decision.smoothed_level.value,
        "should_alert": decision.should_alert,
        "in_grace_period": decision.in_grace_period,
        "in_cooldown": decision.in_cooldown,
        "published": published,
        "event": decision.event.to_dict() if decision.event is not None else None,
    }
