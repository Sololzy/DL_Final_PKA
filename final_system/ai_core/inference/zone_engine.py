"""Spatial Zone ROI Mapping engine for Critical & Warning electricity waste detection."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from final_system.shared.schemas import (
    Detection,
    DetectionLabel,
    WasteLevel,
    ZoneConfig,
    ZoneStatus,
)


def point_in_polygon(x: float, y: float, polygon: Iterable[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon check."""
    pts = list(polygon)
    n = len(pts)
    if n < 3:
        return False

    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) if (yj - yi) != 0 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def default_three_zone_layout(
    width: float,
    height: float,
    watts_per_light: float = 36.0,
) -> list[ZoneConfig]:
    """Split a frame vertically into three equal switch zones: A (left), B (middle), C (right)."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    third = width / 3.0
    return [
        ZoneConfig("A", ((0.0, 0.0), (third, 0.0), (third, height), (0.0, height)), watts_per_light),
        ZoneConfig("B", ((third, 0.0), (2 * third, 0.0), (2 * third, height), (third, height)), watts_per_light),
        ZoneConfig("C", ((2 * third, 0.0), (width, 0.0), (width, height), (2 * third, height)), watts_per_light),
    ]


@dataclass(frozen=True)
class RoomAssessment:
    """Single-frame energy audit assessment for a classroom."""

    waste_level: WasteLevel
    total_persons: int
    total_lights_on: int
    total_lights_off: int
    wasted_lights: int
    wasted_watts: float
    zones: list[ZoneStatus]
    reason: str
    unassigned_detections: int = 0


class ZoneEngine:
    """Map person/light detections into ROI zones and classify room waste severity."""

    def __init__(
        self,
        zones: list[ZoneConfig],
        max_lights_per_person: float | None = None,
    ) -> None:
        if not zones:
            raise ValueError("ZoneEngine requires at least one ZoneConfig")
        ids = [z.zone_id for z in zones]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate zone_id found: {ids}")
        if max_lights_per_person is not None and max_lights_per_person <= 0:
            raise ValueError("max_lights_per_person must be positive when provided")
        self.zones = list(zones)
        self.max_lights_per_person = max_lights_per_person

    def locate_zone(self, detection: Detection) -> ZoneConfig | None:
        """Return the first zone containing the detection bounding-box center."""
        cx, cy = detection.bbox.center
        for zone in self.zones:
            if point_in_polygon(cx, cy, zone.polygon):
                return zone
        return None

    def assess(self, detections: Iterable[Detection]) -> RoomAssessment:
        counts: dict[str, dict[str, int]] = {
            z.zone_id: {"person": 0, "light_on": 0, "light_off": 0} for z in self.zones
        }
        total_persons = 0
        total_lights_on = 0
        total_lights_off = 0
        unassigned = 0

        for det in detections:
            if det.label == DetectionLabel.PERSON:
                total_persons += 1
            elif det.label == DetectionLabel.LIGHT_ON:
                total_lights_on += 1
            elif det.label == DetectionLabel.LIGHT_OFF:
                total_lights_off += 1

            zone = self.locate_zone(det)
            if zone is None:
                unassigned += 1
                continue
            counts[zone.zone_id][det.label.value] += 1

        zone_statuses: list[ZoneStatus] = []
        warning_zones: list[str] = []
        total_wasted_lights = 0
        total_wasted_watts = 0.0

        for zone in self.zones:
            c = counts[zone.zone_id]
            persons = c["person"]
            lights_on = c["light_on"]
            lights_off = c["light_off"]
            wasted_lights = 0
            z_level = WasteLevel.NONE

            if persons == 0 and lights_on > 0:
                z_level = WasteLevel.CRITICAL if total_persons == 0 else WasteLevel.WARNING
                wasted_lights = lights_on
                warning_zones.append(zone.zone_id)
            elif (
                self.max_lights_per_person is not None
                and persons > 0
                and lights_on > math.ceil(persons * self.max_lights_per_person)
            ):
                allowed = math.ceil(persons * self.max_lights_per_person)
                wasted_lights = lights_on - allowed
                z_level = WasteLevel.WARNING
                warning_zones.append(zone.zone_id)

            wasted_watts = wasted_lights * zone.watts_per_light
            total_wasted_lights += wasted_lights
            total_wasted_watts += wasted_watts
            zone_statuses.append(
                ZoneStatus(
                    zone_id=zone.zone_id,
                    persons=persons,
                    lights_on=lights_on,
                    lights_off=lights_off,
                    waste_level=z_level,
                    wasted_lights=wasted_lights,
                    wasted_watts=wasted_watts,
                )
            )

        if total_persons == 0 and total_lights_on > 0:
            waste_level = WasteLevel.CRITICAL
            # Include any lights outside defined polygons if whole room is empty.
            if total_wasted_lights < total_lights_on:
                fallback_w = self.zones[0].watts_per_light
                extra = total_lights_on - total_wasted_lights
                total_wasted_lights = total_lights_on
                total_wasted_watts += extra * fallback_w
            reason = f"Empty room with {total_lights_on} light(s) still ON"
        elif warning_zones:
            waste_level = WasteLevel.WARNING
            reason = f"Partial waste in zone(s): {', '.join(warning_zones)}"
        else:
            waste_level = WasteLevel.NONE
            reason = "Normal operation"

        return RoomAssessment(
            waste_level=waste_level,
            total_persons=total_persons,
            total_lights_on=total_lights_on,
            total_lights_off=total_lights_off,
            wasted_lights=total_wasted_lights,
            wasted_watts=round(total_wasted_watts, 2),
            zones=zone_statuses,
            reason=reason,
            unassigned_detections=unassigned,
        )
