"""Glue service connecting ZoneEngine, MultiRoomTemporalManager, and AlertPublisher."""
from __future__ import annotations

from typing import Iterable

from final_system.ai_core.inference import (
    MultiRoomTemporalManager,
    TemporalDecision,
    ZoneEngine,
    default_three_zone_layout,
)
from final_system.backend.app.config import Settings
from final_system.backend.app.services.rabbitmq import AlertPublisher, InMemoryPublisher
from final_system.shared.schemas import Detection, ZoneConfig


class AuditPipelineService:
    """Evaluate room detections, apply temporal filtering, and emit RabbitMQ alerts."""

    def __init__(
        self,
        settings: Settings,
        publisher: AlertPublisher | None = None,
        frame_width: float = 1280.0,
        frame_height: float = 720.0,
        default_watts_per_light: float = 36.0,
    ) -> None:
        self.settings = settings
        self.publisher: AlertPublisher = publisher if publisher is not None else InMemoryPublisher()
        self.frame_width = float(frame_width)
        self.frame_height = float(frame_height)
        self.default_watts_per_light = float(default_watts_per_light)
        self._engines: dict[str, ZoneEngine] = {}
        self.temporal = MultiRoomTemporalManager(
            window_seconds=settings.window_sec,
            vote_ratio=settings.vote_ratio,
            grace_seconds=settings.grace_period_sec,
            cooldown_seconds=settings.cooldown_sec,
            min_samples=settings.min_samples,
        )

    def register_room_zones(
        self,
        room_id: str,
        zones: list[ZoneConfig],
        max_lights_per_person: float | None = None,
    ) -> None:
        self._engines[room_id] = ZoneEngine(zones, max_lights_per_person=max_lights_per_person)

    def get_zone_engine(self, room_id: str) -> ZoneEngine:
        if room_id not in self._engines:
            self._engines[room_id] = ZoneEngine(
                default_three_zone_layout(
                    self.frame_width,
                    self.frame_height,
                    watts_per_light=self.default_watts_per_light,
                )
            )
        return self._engines[room_id]

    def process_detections(
        self,
        room_id: str,
        timestamp: float,
        detections: Iterable[Detection],
        snapshot_url: str | None = None,
    ) -> tuple[TemporalDecision, bool]:
        engine = self.get_zone_engine(room_id)
        assessment = engine.assess(detections)
        decision = self.temporal.update(room_id, timestamp, assessment, snapshot_url=snapshot_url)
        published = False
        if decision.should_alert and decision.event is not None:
            published = self.publisher.publish(decision.event)
        return decision, published
