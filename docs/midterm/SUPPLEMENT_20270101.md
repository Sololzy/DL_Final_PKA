# Đợt dữ liệu bổ sung 01/01/2027

[Bộ V2](DATASET.md) · [Mốc OpenCV V2](OPENCV_BASELINE.md)

Đã tiếp nhận 4 video mới ở 1280 × 720. Nguồn hiện có 52 video của 9 phòng.
Đợt này bổ sung đúng cảnh góc C bật đèn của 2203 và cảnh có cả đèn bật lẫn đèn tắt
ở phòng A7_202. Chỉ gán trạng thái nguồn `mixed` cho A7_202.

| Phòng | Video | Frame qua lọc | Ảnh được chọn | Tập |
|---|---:|---:|---:|---|
| 2203, góc C bật đèn | 1 | 18 | 5 | Train |
| A7_202, góc A mixed | 1 | 18 | 5 | Train |
| A7_202, góc B mixed | 1 | 19 | 5 | Train |
| A7_202, góc C mixed | 1 | 22 | 5 | Train |
| Tổng | 4 | 77 | 20 | Train |

Đã bỏ 2 giây cuối, lấy mẫu mỗi giây và áp dụng ngưỡng lọc mờ, trùng giống V2.
Không có frame bị loại trong 77 mẫu của đợt này. 20 ảnh mới không trùng SHA-256
với 175 ảnh của V2. Các file video gốc giữ nguyên tên.

Các bước chuẩn bị đã hoàn thành gồm tách frame, chọn ảnh, kiểm tra phòng và đóng gói
`03_supplement_20270101_train_unlabeled.zip` trong thư mục nội bộ
`data/yolo_dataset/roboflow/supplement_20270101`.

Ảnh bổ sung đang chờ khung `light` và nhãn ON/OFF từng đèn. Nếu giữ đủ 20 ảnh,
sau khi nhập Roboflow dự kiến có 165 train, 30 valid và 0 test. Toàn bộ A7_202
thuộc train. Hai phòng A8 tiếp tục dành cho test.

Cảnh A7_202 có cả đèn bật và tắt trong ảnh xem thử, nhưng chưa xác minh chỉ một dãy
được bật. Cần đối chiếu bố trí công tắc với người quay trước khi ghi đủ kịch bản
"chỉ bật một dãy". Chưa chạy OpenCV lại với dữ liệu này và chưa thay điểm V2.

Xem hướng dẫn nhập và gán nhãn trong tệp `HUONG_DAN.md` đi kèm gói dữ liệu riêng.

## Đã nhập bản xuất Roboflow V3

Đã đối chiếu 195 ảnh, 1.367 khung, chia 165 train và 30 validation. 1.235 khung cũ giữ nguyên cùng nhãn V2. Có 132 vùng mới chờ duyệt trạng thái, gồm 106 vùng mixed ở A7_202 và 26 vùng góc C bật đèn 2203. Đã tạo ảnh crop và trang review.html trong thư mục riêng phenikaa_v3. Chưa thay kết quả OpenCV V2.

## Đã duyệt trạng thái và chạy OpenCV V3

CSV ngày 01/01/2027 xác nhận 104 ON và 28 OFF cho 132 vùng mới. Nhãn cũ giữ nguyên. Tổng có 983 crop có nhãn sơ bộ, gồm 842 train và 141 validation. Ngưỡng và từng dự đoán validation trùng V2. [Xem báo cáo V3](OPENCV_BASELINE_V3.md).
