"""RabbitMQ publisher for `EnergyAlertEvent` JSON payloads (fanout exchange)."""
from __future__ import annotations

import logging
from typing import Protocol

from final_system.backend.app.config import Settings
from final_system.shared.schemas import EnergyAlertEvent

logger = logging.getLogger(__name__)


class AlertPublisher(Protocol):
    """Protocol implemented by RabbitMQ and in-memory test publishers."""

    def publish(self, event: EnergyAlertEvent) -> bool:
        ...

    def close(self) -> None:
        ...


class InMemoryPublisher:
    """Store published events in memory for unit tests and local dry-runs."""

    def __init__(self) -> None:
        self.events: list[EnergyAlertEvent] = []

    def publish(self, event: EnergyAlertEvent) -> bool:
        self.events.append(event)
        return True

    def close(self) -> None:
        return None


class RabbitMQPublisher:
    """Publish persistent JSON alerts to a durable RabbitMQ fanout exchange."""

    def __init__(self, settings: Settings, connection_factory=None) -> None:
        self.settings = settings
        self._connection_factory = connection_factory
        self._connection = None
        self._channel = None

    def connect(self) -> None:
        if self._channel is not None and not getattr(self._channel, "is_closed", False):
            return
        if self._connection_factory is not None:
            self._connection = self._connection_factory()
        else:
            import pika

            credentials = pika.PlainCredentials(
                self.settings.rabbitmq_user,
                self.settings.rabbitmq_pass,
            )
            params = pika.ConnectionParameters(
                host=self.settings.rabbitmq_host,
                port=self.settings.rabbitmq_port,
                credentials=credentials,
                heartbeat=30,
                blocked_connection_timeout=10,
            )
            self._connection = pika.BlockingConnection(params)

        self._channel = self._connection.channel()
        self._channel.exchange_declare(
            exchange=self.settings.rabbitmq_exchange,
            exchange_type="fanout",
            durable=True,
        )

    def publish(self, event: EnergyAlertEvent) -> bool:
        body = event.to_json().encode("utf-8")
        try:
            self.connect()
            properties = None
            try:
                import pika

                properties = pika.BasicProperties(
                    content_type="application/json",
                    delivery_mode=2,  # persistent message
                )
            except ImportError:
                pass

            kwargs = {
                "exchange": self.settings.rabbitmq_exchange,
                "routing_key": "",
                "body": body,
            }
            if properties is not None:
                kwargs["properties"] = properties
            self._channel.basic_publish(**kwargs)
            return True
        except Exception:
            logger.exception("Failed to publish EnergyAlertEvent %s to RabbitMQ", event.event_id)
            self.close()
            return False

    def close(self) -> None:
        for obj in (self._channel, self._connection):
            if obj is not None:
                try:
                    if not getattr(obj, "is_closed", False):
                        obj.close()
                except Exception:
                    pass
        self._channel = None
        self._connection = None
