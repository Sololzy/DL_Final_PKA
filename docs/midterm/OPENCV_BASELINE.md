# OpenCV Brightness Threshold · Đánh giá giữa kỳ

**Phenikaa V2 · 25/12/2026** · [Bộ dữ liệu và cách chia phòng](DATASET.md) · [Chạy lại thí nghiệm](../../midterm_scratch/experiments/BRIGHTNESS.md)

Thuật toán phân loại đúng **109/141 vùng đèn (77,30%)** trên 30 ảnh của phòng A7_104. Thuật toán nhận ra 70/76 đèn bật nhưng báo bật nhầm 26/65 đèn tắt. Sai số lớn nhất nằm ở góc B.

Đây là kết quả validation trên các vùng đèn đã được khoanh sẵn, với nhãn trạng thái sơ bộ. Phép đo chỉ đánh giá bước phân loại ON/OFF. Hai phòng test vẫn được giữ riêng.

## Cách chọn ngưỡng

1. OpenCV chuyển mỗi vùng đèn từ BGR sang ảnh xám 8 bit bằng `COLOR_BGR2GRAY`. Gọi **b** là trung bình mức xám của mọi pixel trong vùng, từ 0 đến 255.
2. Trên **710 vùng train** của 5 phòng, xét các trung điểm giữa hai mức sáng phân biệt liên tiếp và hai biên 0, 256. Chọn ngưỡng tối đa hóa balanced accuracy, tức trung bình recall của hai lớp. Khi hòa điểm, ưu tiên ít báo bật nhầm hơn.
3. Giữ cố định ngưỡng đã học **T ≈ 137,72**. Dự đoán ON nếu **b ≥ T**, còn lại là OFF. Khi chạy lại, dùng giá trị đầy đủ trong `model.json`.

Sau khi thêm 12 vùng OFF ở phòng 2203, số mẫu train tăng từ 698 lên 710. Ngưỡng tối ưu và cả 141 dự đoán validation giữ nguyên.

## Kết quả trên validation

Chọn ON làm lớp dương. Mỗi mẫu là một vùng đèn.

| Chỉ số | Cách tính | Kết quả |
|---|---:|---:|
| Accuracy | (39 + 70) / 141 | 77,30% |
| Precision | 70 / (70 + 26) | 72,92% |
| Recall | 70 / (70 + 6) | 92,11% |
| F1 | 2 × 70 / (2 × 70 + 26 + 6) | 81,40% |
| Tỷ lệ báo bật nhầm | 26 / (39 + 26) | 40,00% |

![Ma trận nhầm lẫn trên A7_104. Dự đoán đúng 39 OFF và 70 ON, báo bật nhầm 26 và bỏ sót 6.](figures/confusion_matrix.png)

## Khi đèn tắt vẫn có độ sáng cao

Trong khoảng mức xám từ 138 đến dưới 160 có **21 vùng OFF và 43 vùng ON** trên validation. Các vùng OFF này đều vượt ngưỡng. Chỉ dựa vào độ sáng trung bình sẽ khó phân biệt hai trạng thái ở khoảng này.

![Phân bố mức xám của 65 vùng OFF và 76 vùng ON trên validation. Đường dọc là ngưỡng học trên train.](figures/brightness_distribution.png)

| Góc | Số vùng | Đúng OFF | OFF → ON | ON → OFF | Đúng ON | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| A | 44 | 14 | 6 | 0 | 24 | 86,36% |
| B | 51 | 10 | 11 | 5 | 25 | 68,63% |
| C | 46 | 15 | 9 | 1 | 21 | 78,26% |
| **Tổng** | **141** | **39** | **26** | **6** | **70** | **77,30%** |

**Hard negatives** ở đây là 26 vùng có nhãn OFF nhưng bị báo ON. Riêng góc B có 11/21 vùng OFF bị báo bật nhầm và chiếm 16/32 lỗi của cả tập. Một số vùng có nền trần sáng hoặc lưới đèn phản chiếu. Đây là các nguyên nhân có thể làm tăng trung bình mức xám, cần kiểm tra lại trên ảnh toàn cảnh.

Để rà lỗi, tra `crop_id` trong `hard_negatives.csv` rồi đối chiếu `crops.csv` và ảnh gốc. Giữ nhãn theo trạng thái đèn quan sát được. Nhiều vùng có chung ảnh nguồn và toàn bộ validation chỉ thuộc một phòng. Khi so sánh với bộ phân loại khác, giữ cùng tập ảnh và cùng nhãn, sau đó mới đánh giá trên các phòng test khi đã chốt phương pháp.
