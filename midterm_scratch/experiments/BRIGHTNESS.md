# OpenCV Brightness Threshold

Chạy từ thư mục gốc của repo bằng PowerShell. Cài thư viện nếu dùng môi trường mới bằng
`.\.venv\Scripts\python.exe -m pip install -r data/requirements.txt`.

## Chạy lại với dữ liệu mới

```powershell
$python = ".\.venv\Scripts\python.exe"
$script = "midterm_scratch/experiments/brightness_baseline.py"
$crops = "data/cropped_lights/0093dd2342ac/8a6890e33e72"
& $python $script $crops
```

Thay $crops bằng thư mục chứa crops.csv do crop_lights.py xuất sau khi duyệt nhãn.
Nếu bộ mới đã bao gồm ảnh cũ, chỉ truyền bộ mới. Nếu các đợt hoàn toàn rời nhau,
dùng `& $python $script $crops $dotMoi`. Script từ chối crop_id trùng.
Không truyền video gốc. Xem data/README.md cho các bước chuẩn bị ảnh.
Chỉ decision ON và OFF tham gia tính ngưỡng và điểm. Script vẫn đo độ sáng
của ảnh chưa duyệt nhưng không dùng tên video để thay thế quyết định gán nhãn.

Khi mọi phòng đều pending, mỗi lượt giữ riêng một phòng có nhãn để đánh giá.
Dùng các phòng có nhãn còn lại để tìm ngưỡng. Cần ít nhất hai phòng có nhãn và
mỗi tập học phải có cả hai lớp. Các chỉ số gộp tính trên từng ảnh được giữ riêng.
model.json ở chế độ này chứa ngưỡng ước lượng lại từ tất cả ảnh có nhãn để thử nghiệm,
không phải ngưỡng đã dùng chung cho các lượt đánh giá.

## Khi đã chốt phòng

Dùng plan.csv của bước chuẩn bị dữ liệu, gồm cột room,split và mỗi phòng đúng một dòng.
Giá trị hợp lệ là train, val, test, pending. Phòng vắng mặt trong file được coi là pending.
Không đưa phòng đã dùng để phát triển mô hình vào test cuối kỳ.

```powershell
$plan = "data/yolo_dataset/plan.csv"
& $python $script $crops --splits $plan
# Chỉ chạy khi đã chốt phương pháp và nhãn
& $python $script $crops --splits $plan --test
```

Nếu crops.csv đã có split cố định, có thể bỏ --splits. Chế độ thường chỉ đánh giá val
và không đọc pixel test. --test đánh giá test, vẫn chỉ học từ train.
Giữ cố định bộ train, nhãn và cấu hình giữa hai lần chạy để ngưỡng không đổi.

## Đọc kết quả

Mỗi lần chạy in ra đường dẫn trong midterm_scratch/outputs/brightness.
OpenCV đổi ảnh BGR sang xám 8 bit, lấy trung bình toàn bộ vùng crop.
Dự đoán ON nếu giá trị trung bình lớn hơn hoặc bằng ngưỡng.
Ứng viên là trung điểm giữa từng cặp mức sáng liên tiếp trên train và hai biên 0, 256.
Tối đa hóa trung bình recall của ON và OFF. Nếu hòa, ưu tiên ít báo bật nhầm hơn.

- brightness.csv lưu mức sáng và thông tin nguồn. batch là thứ tự thư mục đầu vào từ 1.
- metrics.json lưu phòng học, phòng đánh giá, ngưỡng và các chỉ số. ON là lớp dương.
  Chỉ số không xác định được ghi null hoặc để trống trong CSV.
- predictions.csv và by_view.csv cho phép đối chiếu từng dự đoán và góc quay.
- confusion_matrix.png và brightness_distribution.png dùng các dự đoán ngoài tập học.
- hard_negatives.csv liệt kê các ảnh nhãn OFF bị báo ON, xếp theo mức vượt ngưỡng.
  hard_negatives.png hiển thị tối đa 12 trường hợp. Kiểm tra lại cả ảnh gốc và nhãn trước khi kết luận.

## Lần chạy sơ bộ với bộ 8a6890e33e72

348 ảnh có nhãn tạm từ A2_101 và A4_203, 280 ảnh chưa duyệt.
Không có ảnh 2203 đủ nhãn. 100 TN, 54 FP, 12 FN, 182 TP.
A2_101 có 53/109 ảnh OFF bị báo ON, trong đó góc C chiếm 32/57 ảnh OFF của góc đó.
Một số ảnh có nền trần sáng và đèn phản chiếu sáng nên độ sáng trung bình cao dù nhãn là OFF.
Cần kiểm tra trực tiếp các khung này, nhất là khung nhỏ hoặc không rõ bộ đèn.
A4_203 chỉ sai 1/45 ảnh OFF nhưng góc B chưa có nhãn OFF và góc C chưa có nhãn ON.
Các khung cùng video có tương quan. Không suy rộng điểm này ra toàn bộ phòng học.

Chạy kiểm thử bằng `.\.venv\Scripts\python.exe -m unittest discover -s midterm_scratch/experiments -p test_brightness.py`.

