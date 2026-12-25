"""Shared JSON event schemas for AI inference, FastAPI backend, RabbitMQ workers, and Dashboard."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
import uuid
from typing import Any


class WasteLevel(str, Enum):
    """Severity of detected electricity waste."""

    NONE = "NONE"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"

    @property
    def severity(self) -> int:
        return {"NONE": 0, "WARNING": 1, "CRITICAL": 2}[self.value]


class DetectionLabel(str, Enum):
    """Standardized detection labels emitted by the 2-stage AI pipeline."""

    PERSON = "person"
    LIGHT_ON = "light_on"
    LIGHT_OFF = "light_off"


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned pixel bounding box (x1 < x2, y1 < y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(f"Invalid bounding box coordinates: ({self.x1}, {self.y1}, {self.x2}, {self.y2})")

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)


@dataclass(frozen=True)
class Detection:
    """Single object detection result (optionally tracked with ByteTrack)."""

    label: DetectionLabel | str
    bbox: BoundingBox
    confidence: float = 1.0
    track_id: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.label, str):
            object.__setattr__(self, "label", DetectionLabel(self.label))
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")


@dataclass(frozen=True)
class ZoneConfig:
    """Polygon ROI corresponding to a classroom lighting switch zone (e.g. A, B, C)."""

    zone_id: str
    polygon: tuple[tuple[float, float], ...]
    watts_per_light: float = 36.0

    def __post_init__(self) -> None:
        if not self.zone_id.strip():
            raise ValueError("zone_id must be non-empty")
        if len(self.polygon) < 3:
            raise ValueError(f"Zone {self.zone_id} polygon must have at least 3 vertices")
        if self.watts_per_light <= 0:
            raise ValueError(f"watts_per_light must be positive, got {self.watts_per_light}")


@dataclass(frozen=True)
class ZoneStatus:
    """Per-zone occupancy and lighting summary."""

    zone_id: str
    persons: int
    lights_on: int
    lights_off: int
    waste_level: WasteLevel
    wasted_lights: int
    wasted_watts: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "persons": self.persons,
            "lights_on": self.lights_on,
            "lights_off": self.lights_off,
            "waste_level": self.waste_level.value,
            "wasted_lights": self.wasted_lights,
            "wasted_watts": round(self.wasted_watts, 2),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ZoneStatus":
        return cls(
            zone_id=str(data["zone_id"]),
            persons=int(data["persons"]),
            lights_on=int(data["lights_on"]),
            lights_off=int(data["lights_off"]),
            waste_level=WasteLevel(data["waste_level"]),
            wasted_lights=int(data["wasted_lights"]),
            wasted_watts=float(data["wasted_watts"]),
        )


@dataclass(frozen=True)
class EnergyAlertEvent:
    """JSON event published to RabbitMQ exchange `energy.alerts`."""

    room_id: str
    waste_level: WasteLevel
    total_persons: int
    total_lights_on: int
    total_lights_off: int
    wasted_lights: int
    wasted_watts: float
    zones: list[ZoneStatus]
    reason: str
    snapshot_url: str | None = None
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "room_id": self.room_id,
            "timestamp": self.timestamp,
            "waste_level": self.waste_level.value,
            "total_persons": self.total_persons,
            "total_lights_on": self.total_lights_on,
            "total_lights_off": self.total_lights_off,
            "wasted_lights": self.wasted_lights,
            "wasted_watts": round(self.wasted_watts, 2),
            "reason": self.reason,
            "snapshot_url": self.snapshot_url,
            "zones": [z.to_dict() for z in self.zones],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnergyAlertEvent":
        return cls(
            event_id=str(data["event_id"]),
            room_id=str(data["room_id"]),
            timestamp=str(data["timestamp"]),
            waste_level=WasteLevel(data["waste_level"]),
            total_persons=int(data["total_persons"]),
            total_lights_on=int(data["total_lights_on"]),
            total_lights_off=int(data["total_lights_off"]),
            wasted_lights=int(data["wasted_lights"]),
            wasted_watts=float(data["wasted_watts"]),
            reason=str(data["reason"]),
            snapshot_url=data.get("snapshot_url"),
            zones=[ZoneStatus.from_dict(z) for z in data.get("zones", [])],
        )

    @classmethod
    def from_json(cls, payload: str) -> "EnergyAlertEvent":
        return cls.from_dict(json.loads(payload))
