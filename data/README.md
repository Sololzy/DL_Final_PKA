# Chuẩn bị ảnh gán nhãn

Chạy từ thư mục gốc của repo trong PowerShell. Cài thư viện lần đầu bằng
` .\.venv\Scripts\python.exe -m pip install -r data/requirements.txt `.

```powershell
.\.venv\Scripts\python.exe data/extract_frames.py
.\.venv\Scripts\python.exe data/review_frames.py
.\.venv\Scripts\python.exe data/prepare_dataset.py
```

Đặt video hoặc ảnh tĩnh trong data/raw_videos/<phòng>/ theo mẫu A2_101_A_sang.mp4,
A2_101_B_toi_02.mp4. Giữ mã phòng nhất quán giữa các tên tệp. Xem overview.jpg
và quality.csv trong data/frames/_review trước khi chọn ảnh.

Script cuối bỏ qua ảnh có cờ cảnh báo, chọn tối đa 5 ảnh mỗi phòng/góc/trạng thái.
Đổi số này bằng --per-view. Khi có nhiều ảnh, script lấy ảnh nét nhất trước,
rồi ưu tiên ảnh khác các ảnh đã chọn về nội dung và thời điểm.
Mỗi bộ ảnh nằm trong data/yolo_dataset/roboflow/<mã bộ>/.
Chỉ dùng thư mục images của một bộ. Bộ mới có thể chứa lại ảnh đã gán nhãn.
Đối chiếu sha256 trong manifest.csv để tránh tải trùng. Không tải ảnh có người
nhận diện được lên dự án công khai khi chưa có sự đồng ý.
source_state là trạng thái theo tên nguồn. Kiểm tra từng bóng khi gán nhãn.

Mặc định mọi phòng là pending. Khi có kế hoạch chia tập, sao chép rooms.csv
ra data/yolo_dataset/plan.csv, đặt mỗi phòng vào train, val, test hoặc pending.
Giữ nguyên mã phòng và chạy lại lệnh cuối với --splits data/yolo_dataset/plan.csv.
Phòng chưa có trong kế hoạch vẫn là pending. Không chia ngẫu nhiên theo ảnh
khi xuất dữ liệu đã gán nhãn. Dùng manifest.csv để giữ đúng nhóm phòng.

## Crop đèn và duyệt trạng thái

Trong PowerShell, đặt biến $batch trỏ đến thư mục chứa manifest.csv và boxes.csv.
Mỗi dòng boxes.csv gồm image,xmin,ymin,xmax,ymax tính theo pixel ảnh gốc,
góc dưới phải không thuộc vùng cắt. YOLO chỉ dùng class 0 (light).

```powershell
$batch = "data/yolo_dataset/roboflow/0093dd2342ac"
.\.venv\Scripts\python.exe data/export_light.py $batch
.\.venv\Scripts\python.exe data/crop_lights.py $batch
```

Trong thư mục kết quả được in ra, mở sheets để xem theo số thứ tự.
Xem thêm light_draft/preview trong thư mục nguồn để kiểm tra ngữ cảnh.
Sao chép crops.csv thành decisions.csv rồi sửa cột decision theo từng bộ đèn.
Dùng ON, OFF, REJECT (khung sai) hoặc để trống nếu cần xem lại. Giữ crop_id.
source_state chỉ là thông tin của video. Không dùng để tự gán nhãn từng đèn.
Các cờ kiểm tra ánh sáng lẫn lộn và kính hiện áp dụng cho những cảnh đã thấy
ở 2203 và A4_203. Cần rà soát thủ công khi thêm phòng.

```powershell
.\.venv\Scripts\python.exe data/crop_lights.py $batch --review .\decisions.csv
```

Thay đường dẫn decisions.csv bằng vị trí đã lưu. Dùng một phiên bản kết quả
mỗi lần để tránh đếm ảnh trùng. Thư mục pending chưa được chia tập.
Khi chia tập, giữ nguyên nhóm theo phòng. Không sử dụng review hoặc REJECT để train.
