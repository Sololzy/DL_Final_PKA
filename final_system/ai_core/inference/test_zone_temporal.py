"""Unit tests for shared schemas, Zone ROI Mapping, and Temporal Smoothing."""
from __future__ import annotations

import unittest

from final_system.ai_core.inference import (
    MultiRoomTemporalManager,
    RoomTemporalFilter,
    ZoneEngine,
    default_three_zone_layout,
    point_in_polygon,
)
from final_system.shared.schemas import (
    BoundingBox,
    Detection,
    EnergyAlertEvent,
    WasteLevel,
)


def _det(label: str, x1: float, y1: float, x2: float, y2: float, track_id: int | None = None) -> Detection:
    return Detection(label=label, bbox=BoundingBox(x1, y1, x2, y2), confidence=0.95, track_id=track_id)


class TestZoneEngine(unittest.TestCase):
    def setUp(self) -> None:
        # 900x600 -> A: [0,300), B: [300,600), C: [600,900)
        self.engine = ZoneEngine(default_three_zone_layout(900, 600, watts_per_light=36.0))

    def test_point_in_polygon(self) -> None:
        rect = ((0, 0), (100, 0), (100, 100), (0, 100))
        self.assertTrue(point_in_polygon(50, 50, rect))
        self.assertFalse(point_in_polygon(150, 50, rect))

    def test_invalid_bbox_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BoundingBox(100, 10, 50, 20)

    def test_normal_empty_dark_room(self) -> None:
        res = self.engine.assess([_det("light_off", 50, 20, 150, 60), _det("light_off", 400, 20, 500, 60)])
        self.assertEqual(res.waste_level, WasteLevel.NONE)
        self.assertEqual(res.wasted_lights, 0)
        self.assertEqual(res.wasted_watts, 0.0)

    def test_critical_empty_room_with_lights_on(self) -> None:
        res = self.engine.assess([
            _det("light_on", 50, 20, 150, 60),
            _det("light_on", 400, 20, 500, 60),
            _det("light_on", 700, 20, 800, 60),
        ])
        self.assertEqual(res.waste_level, WasteLevel.CRITICAL)
        self.assertEqual(res.wasted_lights, 3)
        self.assertAlmostEqual(res.wasted_watts, 108.0)

    def test_warning_partial_waste_across_zones(self) -> None:
        # 2 students in Zone A, lights on in A, B, and C
        res = self.engine.assess([
            _det("person", 60, 200, 120, 450, track_id=1),
            _det("person", 150, 200, 210, 450, track_id=2),
            _det("light_on", 50, 20, 150, 60),   # Zone A (OK)
            _det("light_on", 400, 20, 500, 60),  # Zone B (wasted)
            _det("light_on", 700, 20, 800, 60),  # Zone C (wasted)
        ])
        self.assertEqual(res.waste_level, WasteLevel.WARNING)
        self.assertEqual(res.wasted_lights, 2)
        self.assertAlmostEqual(res.wasted_watts, 72.0)
        by_zone = {z.zone_id: z for z in res.zones}
        self.assertEqual(by_zone["A"].waste_level, WasteLevel.NONE)
        self.assertEqual(by_zone["B"].waste_level, WasteLevel.WARNING)
        self.assertEqual(by_zone["C"].waste_level, WasteLevel.WARNING)

    def test_warning_excess_lights_per_person_ratio(self) -> None:
        engine = ZoneEngine(default_three_zone_layout(900, 600, 36.0), max_lights_per_person=1.0)
        res = engine.assess([
            _det("person", 60, 200, 120, 450),
            _det("light_on", 20, 20, 60, 60),
            _det("light_on", 100, 20, 140, 60),
            _det("light_on", 180, 20, 220, 60),
        ])
        self.assertEqual(res.waste_level, WasteLevel.WARNING)
        self.assertEqual(res.wasted_lights, 2)
        self.assertAlmostEqual(res.wasted_watts, 72.0)


class TestTemporalFilterAndSchema(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = ZoneEngine(default_three_zone_layout(900, 600, 36.0))
        self.none_a = self.engine.assess([_det("light_off", 50, 20, 150, 60)])
        self.warn_a = self.engine.assess([
            _det("person", 60, 200, 120, 450),
            _det("light_on", 400, 20, 500, 60),
        ])
        self.crit_a = self.engine.assess([_det("light_on", 50, 20, 150, 60)])

    def test_filters_single_frame_noise(self) -> None:
        flt = RoomTemporalFilter("A9-302", window_seconds=5.0, vote_ratio=0.8, grace_seconds=0.0, min_samples=3)
        self.assertEqual(flt.update(0.0, self.none_a).smoothed_level, WasteLevel.NONE)
        self.assertEqual(flt.update(1.0, self.none_a).smoothed_level, WasteLevel.NONE)
        self.assertEqual(flt.update(2.0, self.crit_a).smoothed_level, WasteLevel.NONE)
        self.assertEqual(flt.update(3.0, self.none_a).smoothed_level, WasteLevel.NONE)

    def test_grace_period_and_reset(self) -> None:
        flt = RoomTemporalFilter("A9-302", window_seconds=5.0, vote_ratio=0.8, grace_seconds=5.0, min_samples=3)
        # Establish sustained WARNING
        for t in (0.0, 1.0, 2.0):
            d = flt.update(t, self.warn_a)
        self.assertEqual(d.smoothed_level, WasteLevel.WARNING)
        self.assertTrue(d.in_grace_period)
        self.assertFalse(d.should_alert)

        # Still within grace at t=6 (elapsed = 6 - 2 = 4s)
        d = flt.update(6.0, self.warn_a)
        self.assertTrue(d.in_grace_period)
        self.assertFalse(d.should_alert)

        # Trigger at t=7 (elapsed = 5s)
        d = flt.update(7.0, self.warn_a, snapshot_url="https://example/snap.jpg")
        self.assertTrue(d.should_alert)
        self.assertIsNotNone(d.event)
        self.assertEqual(d.event.waste_level, WasteLevel.WARNING)

        # JSON round-trip check
        decoded = EnergyAlertEvent.from_json(d.event.to_json())
        self.assertEqual(decoded.room_id, "A9-302")
        self.assertEqual(decoded.wasted_watts, 36.0)
        self.assertEqual(decoded.snapshot_url, "https://example/snap.jpg")

    def test_cooldown_and_escalation(self) -> None:
        flt = RoomTemporalFilter(
            "A9-302", window_seconds=5.0, vote_ratio=0.8, grace_seconds=0.0, cooldown_seconds=300.0, min_samples=3
        )
        for t in (0.0, 1.0, 2.0):
            d = flt.update(t, self.warn_a)
        self.assertTrue(d.should_alert)
        self.assertEqual(d.event.waste_level, WasteLevel.WARNING)

        # Repeat WARNING inside cooldown -> suppressed
        d = flt.update(3.0, self.warn_a)
        self.assertFalse(d.should_alert)
        self.assertTrue(d.in_cooldown)

        # Escalate to CRITICAL -> bypasses cooldown once voted in window
        for t in (10.0, 11.0, 12.0):
            d = flt.update(t, self.crit_a)
        self.assertTrue(d.should_alert)
        self.assertEqual(d.event.waste_level, WasteLevel.CRITICAL)

        # After cooldown expires, alert fires again
        d = flt.update(320.0, self.crit_a)
        d = flt.update(321.0, self.crit_a)
        d = flt.update(322.0, self.crit_a)
        self.assertTrue(d.should_alert)

    def test_multi_room_isolation(self) -> None:
        mgr = MultiRoomTemporalManager(window_seconds=5.0, vote_ratio=0.8, grace_seconds=0.0, min_samples=2)
        mgr.update("A9-301", 0.0, self.crit_a)
        d_301 = mgr.update("A9-301", 1.0, self.crit_a)
        d_302 = mgr.update("A9-302", 1.0, self.none_a)
        self.assertTrue(d_301.should_alert)
        self.assertFalse(d_302.should_alert)


if __name__ == "__main__":
    unittest.main()
