# OpenCV Brightness Threshold

Chạy từ thư mục gốc của repo bằng PowerShell. Cài thư viện nếu dùng môi trường mới bằng
`.\.venv\Scripts\python.exe -m pip install -r data/requirements.txt`.

## Mốc V3 sau khi duyệt dữ liệu bổ sung

Xem [kết quả V3 và lệnh chạy lại](../../docs/midterm/OPENCV_BASELINE_V3.md). V3 dùng 842 crop train và 141 validation. Ngưỡng 137,72, Accuracy 77,30%, F1 81,40%. Các phần V2 bên dưới lưu mốc trước bổ sung.

## Chạy lại kết quả giữa kỳ V2

Xem [báo cáo và phân tích lỗi](../../docs/midterm/OPENCV_BASELINE.md) và
[bảng chia phòng](../../docs/midterm/DATASET.md). Lần chạy ngày 25/12/2026 dùng
710 vùng train để học ngưỡng 137,72 và 141 vùng validation của A7_104 để tính điểm.
Accuracy đạt 77,30% và F1 đạt 81,40% với ON là lớp dương.

Dữ liệu được chia sẻ riêng trong nhóm. Ví dụ dưới đây dùng [bộ V2 đã đối chiếu khung với ảnh gốc](../../data/README.md) và CSV của lần rà 21 vùng ở phòng 2203.
Script cắt ảnh trả về đường dẫn ở dòng cuối. Tên thư mục phụ thuộc vào nội dung tệp mã nguồn, bảng tọa độ và nhãn nên có thể khác giữa hai máy.

```powershell
$python = ".\.venv\Scripts\python.exe"
$script = "midterm_scratch/experiments/brightness_baseline.py"
$batch = "data/yolo_dataset/roboflow/phenikaa_v2"
$review = Join-Path $batch "reviews/d968554a8c23/decisions_phenikaa_v2.csv"
$cropLog = & $python data/crop_lights.py $batch --review $review
if ($LASTEXITCODE -ne 0) { throw "Không tạo được ảnh crop V2" }
$crops = $cropLog | Select-Object -Last 1
& $python $script $crops
```

Đối chiếu `metrics.json` trong thư mục kết quả với 39 TN, 26 FP, 6 FN và 70 TP.
Bộ V2 này chỉ có train và validation. Chỉ dùng tùy chọn `--test` với bộ có thêm
ảnh test đã gán nhãn và sau khi nhóm chốt phương pháp.

## Dùng các bộ dữ liệu khác

Thay $crops bằng thư mục chứa crops.csv do crop_lights.py xuất sau khi duyệt nhãn.
Nếu bộ mới đã bao gồm ảnh cũ, chỉ truyền bộ mới. Nếu các đợt hoàn toàn rời nhau,
dùng `& $python $script $crops $dotMoi`. Script từ chối crop_id trùng.
Không truyền video gốc. Xem [hướng dẫn chuẩn bị dữ liệu](../../data/README.md).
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
# & $python $script $crops --splits $plan --test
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

## Tham khảo lần chạy cũ trên hai phòng (8a6890e33e72)

Lần chạy này dùng cách chia phòng và mẫu khác V2. Không so sánh trực tiếp hai điểm số.

348 ảnh có nhãn tạm từ A2_101 và A4_203, 280 ảnh chưa duyệt.
Không có ảnh 2203 đủ nhãn. 100 TN, 54 FP, 12 FN, 182 TP.
A2_101 có 53/109 ảnh OFF bị báo ON, trong đó góc C chiếm 32/57 ảnh OFF của góc đó.
Một số ảnh có nền trần sáng và đèn phản chiếu sáng nên độ sáng trung bình cao dù nhãn là OFF.
Cần kiểm tra trực tiếp các khung này, nhất là khung nhỏ hoặc không rõ bộ đèn.
A4_203 chỉ sai 1/45 ảnh OFF nhưng góc B chưa có nhãn OFF và góc C chưa có nhãn ON.
Các khung cùng video có tương quan. Không suy rộng điểm này ra toàn bộ phòng học.

## Kiểm thử

Chạy kiểm thử bằng `.\.venv\Scripts\python.exe -m unittest discover -s midterm_scratch/experiments -p test_brightness.py`.

## Bộ kết quả hoàn thiện V2

Lần kiểm tra ngày 31/12/2026 tái lập đủ 141 dự đoán của lần chạy 25/12.
[Tệp JSON](../../docs/midterm/results/opencv_v2_metrics.json) và
[CSV theo góc](../../docs/midterm/results/opencv_v2_by_view.csv) là số liệu tổng hợp
để nhóm đối chiếu với mạng NumPy. Kết quả chỉ áp dụng cho bộ V2 hiện tại, chưa có cảnh chỉ bật một dãy.

Khi cần lưu riêng một lần chạy, thêm `--output` vào lệnh baseline.
Ảnh crop đầu vào phải có `crops.csv` cùng cây thư mục ảnh tương ứng.
Mọi nhãn chưa rõ và REJECT đều nằm ngoài việc học ngưỡng và tính điểm.
