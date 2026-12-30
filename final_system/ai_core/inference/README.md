# Zone ROI Mapping & Temporal Smoothing (Final Core — Kiên)

Module xử lý logic không gian (ROI Zone A/B/C) và lọc nhiễu chuỗi thời gian trước khi bắn sự kiện JSON vào RabbitMQ exchange `energy.alerts`.

## Các thành phần chính

- `final_system/shared/schemas.py`: contract JSON dùng chung cho AI Server, RabbitMQ Workers và Dashboard (`WasteLevel`, `Detection`, `ZoneConfig`, `ZoneStatus`, `EnergyAlertEvent`).
- `zone_engine.py`: ánh xạ tâm bbox `person` / `light_on` / `light_off` vào từng Zone, phát hiện:
  - `CRITICAL`: cả phòng trống (`total_persons == 0`) nhưng vẫn có đèn bật (`total_lights_on > 0`).
  - `WARNING`: phòng có người nhưng còn Zone trống bật đèn (hoặc vượt `max_lights_per_person`).
  - `NONE`: vận hành bình thường.
- `temporal.py`:
  - **Sliding Window Voting** (mặc định `window_seconds=5`, `vote_ratio=0.8`, `min_samples=3`) để loại nhiễu đơn frame.
  - **Grace Period** (mặc định `5s` cho demo, cấu hình 300–600s khi chạy thật).
  - **Cooldown** (mặc định `300s` / phòng) chống spam Telegram; tự động **vượt cooldown nếu mức độ leo thang `WARNING → CRITICAL`**.

## Mẫu JSON `EnergyAlertEvent` (gửi sang RabbitMQ)

```json
{
  "event_id": "a1b2c3...",
  "room_id": "A9-302",
  "timestamp": "2026-12-25T15:00:00+00:00",
  "waste_level": "WARNING",
  "total_persons": 2,
  "total_lights_on": 4,
  "total_lights_off": 2,
  "wasted_lights": 2,
  "wasted_watts": 72.0,
  "reason": "Partial waste in zone(s): B, C",
  "snapshot_url": "https://example/snap.jpg",
  "zones": [
    {"zone_id": "A", "persons": 2, "lights_on": 2, "lights_off": 0, "waste_level": "NONE", "wasted_lights": 0, "wasted_watts": 0.0}
  ]
}
```

## Chạy kiểm thử

```powershell
python -m unittest discover -s final_system/ai_core/inference -p "test_*.py" -v
```

## Export & Benchmark ONNX

```powershell
# Export YOLOv8s (.pt -> .onnx)
python -m final_system.ai_core.inference.export_benchmark export --weights final_system/ai_core/models/best.pt --imgsz 640

# Benchmark FPS / Latency trên CPUExecutionProvider
python -m final_system.ai_core.inference.export_benchmark benchmark --model final_system/ai_core/models/best.onnx --shape 1 3 640 640 --iterations 50
```
