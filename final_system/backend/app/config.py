"""Environment-driven configuration aligned with `.env.example`."""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Mapping


@dataclass(frozen=True)
class Settings:
    """Backend runtime settings loaded from environment variables."""

    rabbitmq_host: str = "localhost"
    rabbitmq_port: int = 5672
    rabbitmq_user: str = "guest"
    rabbitmq_pass: str = "guest"
    rabbitmq_exchange: str = "energy.alerts"

    database_url: str = "sqlite:///./audit_logs.db"

    inference_fps: float = 6.0
    grace_period_sec: float = 5.0
    cooldown_sec: float = 300.0
    window_sec: float = 5.0
    vote_ratio: float = 0.8
    min_samples: int = 3
    conf_person: float = 0.40
    conf_light: float = 0.50

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        src = os.environ if env is None else env
        return cls(
            rabbitmq_host=src.get("RABBITMQ_HOST", "localhost"),
            rabbitmq_port=int(src.get("RABBITMQ_PORT", "5672")),
            rabbitmq_user=src.get("RABBITMQ_USER", "guest"),
            rabbitmq_pass=src.get("RABBITMQ_PASS", "guest"),
            rabbitmq_exchange=src.get("RABBITMQ_EXCHANGE", "energy.alerts"),
            database_url=src.get("DATABASE_URL", "sqlite:///./audit_logs.db"),
            inference_fps=float(src.get("INFERENCE_FPS", "6")),
            grace_period_sec=float(src.get("GRACE_PERIOD_SEC", "5")),
            cooldown_sec=float(src.get("COOLDOWN_SEC", "300")),
            window_sec=float(src.get("WINDOW_SEC", "5")),
            vote_ratio=float(src.get("VOTE_RATIO", "0.8")),
            min_samples=int(src.get("MIN_SAMPLES", "3")),
            conf_person=float(src.get("CONF_PERSON", "0.40")),
            conf_light=float(src.get("CONF_LIGHT", "0.50")),
        )
