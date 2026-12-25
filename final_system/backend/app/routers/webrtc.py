"""WebRTC signaling endpoint (`aiortc`) for low-latency phone/CCTV camera ingestion."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/api/v1/webrtc", tags=["webrtc"])

_PEER_CONNECTIONS: set[object] = set()


class WebRTCOffer(BaseModel):
    sdp: str
    type: str = "offer"
    room_id: str


@router.post("/offer")
async def webrtc_offer(offer: WebRTCOffer) -> dict[str, str]:
    try:
        from aiortc import RTCPeerConnection, RTCSessionDescription
    except ImportError as exc:
        raise HTTPException(
            status_code=501,
            detail="aiortc is not installed. Install final_system/backend/requirements.txt to enable WebRTC.",
        ) from exc

    pc = RTCPeerConnection()
    _PEER_CONNECTIONS.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange() -> None:
        if pc.connectionState in ("failed", "closed"):
            await pc.close()
            _PEER_CONNECTIONS.discard(pc)

    @pc.on("track")
    def on_track(track) -> None:
        # AI ONNX frame consumer attaches here in feat/kien-yolo-onnx.
        _ = (track, offer.room_id)

    await pc.setRemoteDescription(RTCSessionDescription(sdp=offer.sdp, type=offer.type))
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    return {
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type,
        "room_id": offer.room_id,
    }


async def close_peer_connections() -> None:
    while _PEER_CONNECTIONS:
        pc = _PEER_CONNECTIONS.pop()
        await pc.close()
