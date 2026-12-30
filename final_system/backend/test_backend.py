"""Unit tests for backend config, RabbitMQ publisher wrapper, and AuditPipelineService."""
from __future__ import annotations

from pathlib import Path
import unittest

from final_system.backend.app.config import Settings
from final_system.backend.app.services.audit_pipeline import AuditPipelineService
from final_system.backend.app.services.rabbitmq import InMemoryPublisher, RabbitMQPublisher
from final_system.shared.schemas import BoundingBox, Detection, EnergyAlertEvent, WasteLevel


class _FakeChannel:
    def __init__(self) -> None:
        self.is_closed = False
        self.exchanges: list[tuple[str, str, bool]] = []
        self.published: list[dict] = []

    def exchange_declare(self, exchange: str, exchange_type: str, durable: bool) -> None:
        self.exchanges.append((exchange, exchange_type, durable))

    def basic_publish(self, **kwargs) -> None:
        self.published.append(kwargs)

    def close(self) -> None:
        self.is_closed = True


class _FakeConnection:
    def __init__(self) -> None:
        self.is_closed = False
        self.fake_channel = _FakeChannel()

    def channel(self) -> _FakeChannel:
        return self.fake_channel

    def close(self) -> None:
        self.is_closed = True


class TestBackendInfra(unittest.TestCase):
    def test_settings_from_env(self) -> None:
        cfg = Settings.from_env(
            {
                "RABBITMQ_HOST": "mq.local",
                "RABBITMQ_PORT": "5673",
                "RABBITMQ_EXCHANGE": "custom.alerts",
                "GRACE_PERIOD_SEC": "12",
                "COOLDOWN_SEC": "600",
                "INFERENCE_FPS": "8",
            }
        )
        self.assertEqual(cfg.rabbitmq_host, "mq.local")
        self.assertEqual(cfg.rabbitmq_port, 5673)
        self.assertEqual(cfg.rabbitmq_exchange, "custom.alerts")
        self.assertEqual(cfg.grace_period_sec, 12.0)
        self.assertEqual(cfg.cooldown_sec, 600.0)
        self.assertEqual(cfg.inference_fps, 8.0)

    def test_audit_pipeline_publishes_after_grace(self) -> None:
        cfg = Settings(grace_period_sec=2.0, cooldown_sec=60.0, window_sec=5.0, vote_ratio=0.8, min_samples=2)
        pub = InMemoryPublisher()
        svc = AuditPipelineService(cfg, publisher=pub)

        crit_dets = [Detection("light_on", BoundingBox(10, 10, 100, 50), 0.95)]

        d0, p0 = svc.process_detections("A9-302", 0.0, crit_dets)
        d1, p1 = svc.process_detections("A9-302", 1.0, crit_dets)
        self.assertFalse(p0)
        self.assertFalse(p1)
        self.assertTrue(d1.in_grace_period)

        d2, p2 = svc.process_detections("A9-302", 3.5, crit_dets, snapshot_url="https://example/s.jpg")
        self.assertTrue(p2)
        self.assertTrue(d2.should_alert)
        self.assertEqual(len(pub.events), 1)
        self.assertEqual(pub.events[0].waste_level, WasteLevel.CRITICAL)
        self.assertEqual(pub.events[0].snapshot_url, "https://example/s.jpg")

    def test_rabbitmq_publisher_declares_fanout_and_publishes_json(self) -> None:
        conn = _FakeConnection()
        cfg = Settings(rabbitmq_exchange="energy.alerts")
        pub = RabbitMQPublisher(cfg, connection_factory=lambda: conn)

        svc = AuditPipelineService(Settings(grace_period_sec=0.0, min_samples=1), publisher=pub)
        decision, published = svc.process_detections(
            "A2-101",
            0.0,
            [Detection("light_on", BoundingBox(20, 20, 80, 60), 0.9)],
        )
        self.assertTrue(decision.should_alert)
        self.assertTrue(published)
        self.assertEqual(conn.fake_channel.exchanges, [("energy.alerts", "fanout", True)])
        self.assertEqual(len(conn.fake_channel.published), 1)

        raw = conn.fake_channel.published[0]["body"].decode("utf-8")
        decoded = EnergyAlertEvent.from_json(raw)
        self.assertEqual(decoded.room_id, "A2-101")
        self.assertEqual(decoded.waste_level, WasteLevel.CRITICAL)
        pub.close()
        self.assertTrue(conn.is_closed)

    def test_docker_compose_exists(self) -> None:
        compose_path = Path(__file__).resolve().parents[2] / "docker-compose.yml"
        self.assertTrue(compose_path.is_file())
        content = compose_path.read_text(encoding="utf-8")
        self.assertIn("rabbitmq:3.13-management-alpine", content)
        self.assertIn("rabbitmq-diagnostics", content)
        self.assertIn("postgres:", content)


if __name__ == "__main__":
    unittest.main()
