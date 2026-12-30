"""Temporal smoothing (sliding-window voting), Grace Period, and Cooldown filter."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from final_system.shared.schemas import EnergyAlertEvent, WasteLevel

from .zone_engine import RoomAssessment


@dataclass(frozen=True)
class TemporalDecision:
    """Result of passing one frame's RoomAssessment through temporal filtering."""

    room_id: str
    raw_level: WasteLevel
    smoothed_level: WasteLevel
    should_alert: bool
    in_grace_period: bool
    in_cooldown: bool
    vote_ratio: float
    grace_elapsed_s: float
    cooldown_remaining_s: float
    event: EnergyAlertEvent | None = None


class RoomTemporalFilter:
    """Suppress transient frame noise and Telegram alert spam for a single room."""

    def __init__(
        self,
        room_id: str,
        window_seconds: float = 5.0,
        vote_ratio: float = 0.8,
        grace_seconds: float = 5.0,
        cooldown_seconds: float = 300.0,
        min_samples: int = 3,
    ) -> None:
        if not room_id.strip():
            raise ValueError("room_id must be non-empty")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if not (0.5 <= vote_ratio <= 1.0):
            raise ValueError("vote_ratio must be in [0.5, 1.0]")
        if grace_seconds < 0 or cooldown_seconds < 0:
            raise ValueError("grace_seconds and cooldown_seconds must be non-negative")
        if min_samples < 1:
            raise ValueError("min_samples must be >= 1")

        self.room_id = room_id
        self.window_seconds = float(window_seconds)
        self.vote_ratio = float(vote_ratio)
        self.grace_seconds = float(grace_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self.min_samples = int(min_samples)

        self._window: deque[tuple[float, WasteLevel]] = deque()
        self._waste_since: float | None = None
        self._last_alert_time: float | None = None
        self._last_alert_level: WasteLevel = WasteLevel.NONE

    def _prune(self, timestamp: float) -> None:
        cutoff = timestamp - self.window_seconds
        while self._window and self._window[0][0] < cutoff:
            self._window.popleft()

    def _vote(self) -> tuple[WasteLevel, float]:
        total = len(self._window)
        if total < self.min_samples:
            return WasteLevel.NONE, 0.0

        crit_count = sum(1 for _, lvl in self._window if lvl == WasteLevel.CRITICAL)
        warn_count = sum(1 for _, lvl in self._window if lvl == WasteLevel.WARNING)
        waste_ratio = (crit_count + warn_count) / total
        crit_ratio = crit_count / total

        if crit_ratio >= self.vote_ratio:
            return WasteLevel.CRITICAL, crit_ratio
        if waste_ratio >= self.vote_ratio:
            return WasteLevel.WARNING, waste_ratio
        return WasteLevel.NONE, 1.0 - waste_ratio

    def update(
        self,
        timestamp: float,
        assessment: RoomAssessment,
        snapshot_url: str | None = None,
    ) -> TemporalDecision:
        raw_level = assessment.waste_level
        self._window.append((float(timestamp), raw_level))
        self._prune(float(timestamp))

        smoothed_level, ratio = self._vote()

        if smoothed_level == WasteLevel.NONE:
            self._waste_since = None
            return TemporalDecision(
                room_id=self.room_id,
                raw_level=raw_level,
                smoothed_level=smoothed_level,
                should_alert=False,
                in_grace_period=False,
                in_cooldown=False,
                vote_ratio=ratio,
                grace_elapsed_s=0.0,
                cooldown_remaining_s=self._cooldown_remaining(timestamp),
                event=None,
            )

        if self._waste_since is None:
            self._waste_since = float(timestamp)
        grace_elapsed = float(timestamp) - self._waste_since

        if grace_elapsed < self.grace_seconds:
            return TemporalDecision(
                room_id=self.room_id,
                raw_level=raw_level,
                smoothed_level=smoothed_level,
                should_alert=False,
                in_grace_period=True,
                in_cooldown=False,
                vote_ratio=ratio,
                grace_elapsed_s=grace_elapsed,
                cooldown_remaining_s=self._cooldown_remaining(timestamp),
                event=None,
            )

        cooldown_remaining = self._cooldown_remaining(timestamp)
        escalated = smoothed_level.severity > self._last_alert_level.severity
        if cooldown_remaining > 0.0 and not escalated:
            return TemporalDecision(
                room_id=self.room_id,
                raw_level=raw_level,
                smoothed_level=smoothed_level,
                should_alert=False,
                in_grace_period=False,
                in_cooldown=True,
                vote_ratio=ratio,
                grace_elapsed_s=grace_elapsed,
                cooldown_remaining_s=cooldown_remaining,
                event=None,
            )

        self._last_alert_time = float(timestamp)
        self._last_alert_level = smoothed_level
        event = EnergyAlertEvent(
            room_id=self.room_id,
            waste_level=smoothed_level,
            total_persons=assessment.total_persons,
            total_lights_on=assessment.total_lights_on,
            total_lights_off=assessment.total_lights_off,
            wasted_lights=assessment.wasted_lights,
            wasted_watts=assessment.wasted_watts,
            zones=assessment.zones,
            reason=assessment.reason,
            snapshot_url=snapshot_url,
        )
        return TemporalDecision(
            room_id=self.room_id,
            raw_level=raw_level,
            smoothed_level=smoothed_level,
            should_alert=True,
            in_grace_period=False,
            in_cooldown=False,
            vote_ratio=ratio,
            grace_elapsed_s=grace_elapsed,
            cooldown_remaining_s=0.0,
            event=event,
        )

    def _cooldown_remaining(self, timestamp: float) -> float:
        if self._last_alert_time is None:
            return 0.0
        return max(0.0, self.cooldown_seconds - (float(timestamp) - self._last_alert_time))


class MultiRoomTemporalManager:
    """Manage independent RoomTemporalFilter instances across multiple classrooms."""

    def __init__(
        self,
        window_seconds: float = 5.0,
        vote_ratio: float = 0.8,
        grace_seconds: float = 5.0,
        cooldown_seconds: float = 300.0,
        min_samples: int = 3,
    ) -> None:
        self._defaults = dict(
            window_seconds=window_seconds,
            vote_ratio=vote_ratio,
            grace_seconds=grace_seconds,
            cooldown_seconds=cooldown_seconds,
            min_samples=min_samples,
        )
        self._filters: dict[str, RoomTemporalFilter] = {}

    def get_filter(self, room_id: str) -> RoomTemporalFilter:
        if room_id not in self._filters:
            self._filters[room_id] = RoomTemporalFilter(room_id=room_id, **self._defaults)
        return self._filters[room_id]

    def update(
        self,
        room_id: str,
        timestamp: float,
        assessment: RoomAssessment,
        snapshot_url: str | None = None,
    ) -> TemporalDecision:
        return self.get_filter(room_id).update(timestamp, assessment, snapshot_url=snapshot_url)
