"""FastAPI application entry point for Smart Campus Energy Audit v2.0."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from final_system.backend.app.config import Settings
from final_system.backend.app.routers import audit, health, webrtc
from final_system.backend.app.services.audit_pipeline import AuditPipelineService
from final_system.backend.app.services.rabbitmq import RabbitMQPublisher


def create_app(settings: Settings | None = None, publisher=None) -> FastAPI:
    cfg = settings if settings is not None else Settings.from_env()
    pub = publisher if publisher is not None else RabbitMQPublisher(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        await webrtc.close_peer_connections()
        app.state.pipeline.publisher.close()

    app = FastAPI(
        title="Smart Campus Energy Audit v2.0",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.pipeline = AuditPipelineService(settings=cfg, publisher=pub)

    app.include_router(health.router)
    app.include_router(audit.router)
    app.include_router(webrtc.router)
    return app


app = create_app()
