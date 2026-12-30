# Backend & Infrastructure (Final Core — Kiên)

Dựng sẵn hạ tầng **Docker Compose (RabbitMQ + PostgreSQL tùy chọn)**, **FastAPI**, **RabbitMQ Publisher** (exchange fanout `energy.alerts`) và **WebRTC Signaling (`aiortc`)** khớp trực tiếp với biến môi trường trong `.env.example`.

## 1. Khởi chạy RabbitMQ bằng Docker

```powershell
# Mặc định (chạy RabbitMQ + Management UI tại http://localhost:15672)
docker compose up -d

# Nếu muốn chạy kèm PostgreSQL
docker compose --profile postgres up -d
```

## 2. Chạy FastAPI Backend

```powershell
python -m pip install -r final_system/backend/requirements.txt
copy .env.example .env
uvicorn final_system.backend.app.main:app --reload --port 8000
```

Các endpoint chính:
- `GET /health` — kiểm tra trạng thái server.
- `POST /api/v1/audit/frame` — nhận danh sách detection (`person`/`light_on`/`light_off`), chạy `ZoneEngine` + `RoomTemporalFilter`, và publish `EnergyAlertEvent` sang RabbitMQ khi vượt Grace Period.
- `POST /api/v1/webrtc/offer` — signaling SDP (`aiortc`) nhận stream camera điện thoại/CCTV.

## 3. Chạy kiểm thử

```powershell
python -m unittest discover -s final_system/backend -p "test_*.py" -v
```
