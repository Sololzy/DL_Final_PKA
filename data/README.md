# Chuẩn bị ảnh gán nhãn

## Dữ liệu giữa kỳ V2

Xem [thống kê và phân chia theo phòng](../docs/midterm/DATASET.md) và
[kết quả OpenCV](../docs/midterm/OPENCV_BASELINE.md). Video, ảnh và CSV chi tiết được chia sẻ riêng trong nhóm.

- **Dùng 851 ảnh phân loại đã đóng gói.** Giải nén `cnn_train_val_851.zip` và giữ nguyên thư mục `train` (710 ảnh) và `val` (141 ảnh). Mỗi tập có hai lớp `ON` và `OFF`.
- **Chạy lại OpenCV.** Làm theo [hướng dẫn thực nghiệm](../midterm_scratch/experiments/BRIGHTNESS.md). Script cần `crops.csv` cùng cây thư mục ảnh tương ứng.
- **Chuẩn bị ảnh từ video mới.** Làm theo các bước bên dưới. Việc chạy lại script chọn ảnh không tái tạo các quyết định gán nhãn thủ công trên Roboflow.

## Tách frame và chọn ảnh

Chạy từ thư mục gốc của repo trong PowerShell. Cài thư viện lần đầu bằng
`.\.venv\Scripts\python.exe -m pip install -r data/requirements.txt`.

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

## Tạo lại ảnh crop từ nhãn V2

Để tái tạo đúng bộ V2, dùng thư mục nội bộ `data/yolo_dataset/roboflow/phenikaa_v2`
chứa ảnh gốc, `manifest.csv`, `boxes.csv` và CSV đã duyệt. Đây là bộ đã đối chiếu
tọa độ YOLO với ảnh gốc. Tệp ZIP tải trực tiếp từ Roboflow chỉ chứa ảnh xuất và nhãn YOLO,
không có quyết định ON/OFF của nhóm.

```powershell
$python = ".\.venv\Scripts\python.exe"
$batch = "data/yolo_dataset/roboflow/phenikaa_v2"
$review = Join-Path $batch "reviews/d968554a8c23/decisions_phenikaa_v2.csv"
& $python data/crop_lights.py $batch --review $review
```

Dùng thư mục in ở dòng cuối làm đầu vào cho OpenCV. Kiểm tra trong `crops.csv`
có 482 ON, 369 OFF, 375 vùng chưa rõ và 9 REJECT. Mỗi lần thay đổi khung hoặc nhãn,
kiểm tra lại `crop_id` và số lượng theo phòng trước khi chạy thí nghiệm mới.

## Crop đèn và duyệt trạng thái cho bộ mới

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

## Video có cả đèn bật và tắt

Dùng tên `ROOM_A_mixed.mp4` cho cảnh ánh sáng hỗn hợp. Với cách lưu hiện tại của nhóm,
`A7_202_nua_sang_toi/A7_202_A.mp4` (hoặc góc B/C) cũng được nhận là phòng
`A7_202`, trạng thái nguồn `mixed`. Folder mô tả kịch bản không tạo thành mã phòng mới.
Tên thiếu trạng thái chỉ được nhận khi mã phòng trong tên và folder khớp nhau.

Mỗi vùng đèn trong cảnh mixed cần được duyệt ON/OFF riêng. Tên nguồn không quyết định
nhãn của vùng cắt. Giữ cả phòng A7_202 trong train khi bổ sung vào bộ hiện tại.

Kiểm thử nhận tên và bỏ 2 giây cuối bằng
`.\.venv\Scripts\python.exe -m unittest discover -s data -p test_extract_frames.py`.
