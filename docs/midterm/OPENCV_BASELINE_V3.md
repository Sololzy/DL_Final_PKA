# OpenCV Brightness Threshold V3

**Ngày 01/01/2027** · [Bộ V2 và lịch sử dữ liệu](DATASET.md) · [Đợt bổ sung](SUPPLEMENT_20270101.md)

Sau khi duyệt đủ 132 vùng mới, bộ phân loại có **983 crop có nhãn sơ bộ**, gồm
842 train và 141 validation. Nhãn mới gồm 104 ON và 28 OFF. Toàn bộ quyết định V2
được giữ lại. Có 375 vùng chưa rõ và 9 vùng loại không tham gia học ngưỡng hoặc tính điểm.

Train thuộc 6 phòng, gồm 2203, A2_101, A4_203, A6_103, A7_103 và A7_202.
Validation vẫn là phòng A7_104. Hai phòng A8 chưa được đánh giá.

## Kết quả validation

Ngưỡng được học lại chỉ từ 842 vùng train bằng cách tối đa hóa trung bình recall của
hai lớp, khi hòa ưu tiên ít dự đoán bật nhầm hơn. Ngưỡng giữ nguyên ở khoảng 137,72.

| Chỉ số | V2 | V3 |
|---|---:|---:|
| Crop train | 710 | 842 |
| Crop validation | 141 | 141 |
| Accuracy | 77,30% | 77,30% |
| Precision ON | 72,92% | 72,92% |
| Recall ON | 92,11% | 92,11% |
| F1 ON | 81,40% | 81,40% |
| TN / FP / FN / TP | 39 / 26 / 6 / 70 | 39 / 26 / 6 / 70 |

Đã đối chiếu theo crop_id, toàn bộ 141 dự đoán trùng V2. Thứ tự dòng trong CSV có thể
thay đổi do thứ tự ảnh khi xuất Roboflow. Dữ liệu train tăng nhưng ngưỡng tối ưu giữ
nguyên nên kết quả validation giữ nguyên.

![Ma trận nhầm lẫn V3](figures/confusion_matrix.png)

![Phân bố độ sáng V3](figures/brightness_distribution.png)

[Chỉ số JSON V3](results/opencv_v3_metrics.json) · [Chỉ số theo góc](results/opencv_v3_by_view.csv)

## Phân tích Hard Negatives và giới hạn

26/65 vùng OFF bị báo ON (40%). Góc B có 11 lần báo bật nhầm và 5 lần bỏ sót, chiếm
16/32 lỗi. Nhiều vùng có nền trần sáng hoặc lưới phản chiếu, cần đối chiếu toàn cảnh
để xác minh nguyên nhân. Danh sách lỗi và ảnh đối chiếu nằm trong bộ kết quả riêng.

Phòng A7_202 có 78 ON và 28 OFF đã gán nhãn. Các vùng này đều được dự đoán đúng trên
train. Chưa đánh giá kịch bản mixed trên phòng độc lập. Không dùng kết quả trên train
để thay các chỉ số validation hoặc kết luận về phòng mới.

Video đều là 720p và nhãn trạng thái vẫn là nhãn sơ bộ. Mốc V3 chưa có dự đoán mạng NumPy
để đối chứng. Khi mô hình NumPy sẵn sàng, dùng cùng 842 vùng train và 141 validation để
so sánh, sau đó chốt phương pháp trước khi đánh giá hai phòng test.

## Chạy lại

Dùng bộ riêng `data/yolo_dataset/roboflow/phenikaa_v3` có ảnh gốc, manifest và boxes.
CSV đã duyệt nằm trong `reviews/5c15ffa8deae/decisions_phenikaa_v3.csv`.

```powershell
$python = ".\.venv\Scripts\python.exe"
$batch = "data/yolo_dataset/roboflow/phenikaa_v3"
$review = Join-Path $batch "reviews/5c15ffa8deae/decisions_phenikaa_v3.csv"
$cropLog = & $python data/crop_lights.py $batch --review $review
if ($LASTEXITCODE -ne 0) { throw "Khong tao duoc crop V3" }
$crops = $cropLog | Select-Object -Last 1
& $python midterm_scratch/experiments/brightness_baseline.py $crops
```

Gói bàn giao riêng `cnn_train_val_983.zip` chỉ chứa ảnh phân loại. Để chạy baseline
cần thêm `crops.csv` và đúng cây ảnh crop được tạo bằng lệnh trên.
