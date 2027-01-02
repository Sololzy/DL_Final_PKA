# Bộ dữ liệu đèn phòng học Phenikaa V2

**Mốc giữa kỳ · 25/12/2026** · [Kết quả OpenCV](OPENCV_BASELINE.md) · [Hướng dẫn xử lý dữ liệu](../../data/README.md)

> Cập nhật 01/01/2027 — Đã duyệt đủ 132 vùng mới của V3. Bộ hiện có 195 ảnh, 1.367 khung và 983 crop ON/OFF sơ bộ (842 train, 141 val). [Kết quả OpenCV V3](OPENCV_BASELINE_V3.md). Các bảng V2 bên dưới ghi mốc trước bổ sung.

Nhóm chọn 235 ảnh toàn cảnh từ 8 phòng. Trong đó, 175 ảnh dùng cho train và validation đã có khung đèn trên Roboflow V2. Hai phòng còn lại có 60 ảnh dành riêng cho test. Từ các khung đèn ở 6 phòng đầu, nhóm lấy được **851 vùng có nhãn ON/OFF sơ bộ** để so sánh các bộ phân loại.

## Phân chia theo phòng

Mọi video, khung hình và vùng đèn của cùng một phòng thuộc cùng một tập. Giữ nguyên phân chia này khi huấn luyện để tránh đưa các góc quay của cùng phòng vào cả train và validation.

| Tập | Phòng | Ảnh toàn cảnh | Khung `light` trong V2 | Vùng có nhãn ON/OFF |
|---|---|---:|---:|---:|
| Train | 2203 (25 ảnh), A2_101, A4_203, A6_103, A7_103 (30 ảnh mỗi phòng còn lại) | 145 | 1.056 | 710 |
| Validation | A7_104 | 30 | 179 | 141 |
| Test | A8_101, A8_102 | 60 | Chưa đưa vào V2 | Chưa đánh giá |

Bản xuất Roboflow `Phenikaa_Light_Detection_v2` có 145 ảnh trong `train`, 30 ảnh trong `valid` và 0 ảnh test. Các script trong repo dùng tên `val` cho validation. Không dùng hai phòng A8 để chọn ngưỡng, sửa mô hình hoặc chọn siêu tham số.

## Từ video đến khung đèn

1. **Thu thập.** Có 48 video 1280 × 720 ở các góc A, B, C. Tên `sang` và `toi` ghi trạng thái công tắc lúc quay. Phòng 2203 có hai video góc C tắt đèn và thiếu góc C bật đèn.
2. **Tách và lọc.** Lấy mẫu mỗi giây, bỏ 2 giây cuối mỗi video. Trong 971 mẫu, loại 144 mẫu mờ và 1 mẫu quá giống mẫu đã giữ trước đó. Còn 826 khung hình.
3. **Chọn ảnh.** Chọn tối đa 5 ảnh cho mỗi tổ hợp phòng, góc và trạng thái. Bộ 235 ảnh gồm 212 ảnh qua bộ lọc và 23 ảnh thiếu sáng giữ lại sau khi xem xét. Chạy lại quy trình mặc định có thể bỏ qua 23 ảnh này.
4. **Phát hiện đèn.** Dùng một lớp YOLO, mã `0` là `light`. Mỗi khung bao một bộ đèn trần, kể cả đèn tắt. Cả 175 ảnh V2 đều có tệp nhãn và ít nhất một khung.
5. **Phân loại trạng thái.** Áp tọa độ khung V2 lên ảnh gốc cùng kích thước rồi cắt từng vùng thành PNG. Giữ mã vùng `crop_id` để đối chiếu khi sửa nhãn. Trạng thái công tắc là thông tin hỗ trợ khi rà từng vùng.

## Kiểm kê nhãn phân loại

| Tập | ON | OFF | Chưa xác định | Loại | Tổng khung |
|---|---:|---:|---:|---:|---:|
| Train | 406 | 304 | 337 | 9 | 1.056 |
| Validation | 76 | 65 | 38 | 0 | 179 |
| **Tổng** | **482** | **369** | **375** | **9** | **1.235** |

Trong 21 khung vừa duyệt ở 5 ảnh `2203_A_toi`, 12 khung được gán OFF và 9 khung bị loại khỏi tập phân loại. 839 nhãn ON/OFF còn lại được kế thừa từ lần duyệt trước. Thao tác loại trên máy không sửa khung YOLO trên Roboflow.

375 vùng chưa xác định gồm 221 vùng sát mép, 56 vùng nhỏ, 7 vùng vừa nhỏ vừa sát mép và 91 vùng cần xác minh đối tượng hoặc trạng thái. Cả 375 vùng này và 9 vùng bị loại đều nằm ngoài tập huấn luyện và đánh giá trạng thái.

## Bàn giao và nội dung cần xác nhận

- Gói riêng `cnn_train_val_851.zip` chứa ảnh PNG theo `train/ON`, `train/OFF`, `val/ON`, `val/OFF`. Dùng `cnn_manifest.csv` đi kèm để tra phòng, ảnh nguồn và tọa độ. Khi so sánh với OpenCV, dùng cùng 141 vùng validation.
- **Đối chiếu kịch bản.** Người thu thập xác nhận video hiện quay bật hết hoặc tắt hết. Một số phòng có ánh sáng tự nhiên và không có rèm. Chưa có cảnh chỉ bật một dãy. Có một số video có một người đứng hoặc ngồi, cần chọn cảnh cho thấy người bị bàn che một phần để xác nhận kịch bản ngồi khuất bàn.
- **Độ phân giải.** Video hiện là 720p, khác yêu cầu 1080p trong [phân công](../TEAM_WORKFLOW.md). Có thể dùng bộ hiện tại để thực nghiệm và ghi rõ điều kiện này, cần nhóm thống nhất mức chấp nhận khi chốt dữ liệu.
- Kiểm tra 9 khung bị loại trong dự án Roboflow trước khi chốt nhãn phát hiện. Nếu bổ sung `2203_C_sang`, giữ phòng 2203 trong train và ghi phiên bản dữ liệu mới.
- Video, ảnh có người, tệp nhãn chi tiết và gói ảnh chỉ chia sẻ riêng trong nhóm. Repo lưu mã nguồn, thống kê và biểu đồ tổng hợp.
