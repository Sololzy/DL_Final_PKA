# Hướng dẫn Quy trình Code & Git cho Nhóm 3 Người
**Dự án:** Smart Campus Energy Audit v2.0 (Fundamental of Deep Learning — Phenikaa University)  
**Repository:** `https://github.com/Sololzy/DL_Final_PKA.git`

---

## 1. Phân công Vai trò & Phạm vi Thư mục

Để 3 người code song song **không bị đè code (conflict)**, mỗi người chịu trách nhiệm chính các thư mục sau:

| Thành viên | Vai trò & Mức độ | Nhiệm vụ chính (Midterm & Final) | Thư mục sở hữu chính |
| :--- | :--- | :--- | :--- |
| **Kiên (Leader)** | **Core AI, ONNX, WebRTC & Infra Lead** *(Nặng & Khó nhất)* | - **Midterm:** Mạng nơ-ron thuần NumPy (`Shallow/Deep NN`, `L2`, `Dropout`, `BatchNorm`, 4 Optimizers).<br>- **Final:** Fine-tune `YOLOv8s`, Zone ROI Mapping, `ByteTrack` + Temporal Smoothing, Export & Benchmark `ONNX Runtime`; dựng `docker-compose.yml` (RabbitMQ + DB); code FastAPI + WebRTC (`aiortc`) nhận stream camera, tích hợp Grace Period/Cooldown & publish JSON vào RabbitMQ.<br>- **Git:** Duyệt PR vào `dev` và **là người duy nhất được merge `dev` $\rightarrow$ `main`**. | - `midterm_scratch/src/`<br>- `final_system/ai_core/inference/`<br>- `final_system/backend/`<br>- `final_system/shared/`<br>- `docker-compose.yml` |
| **Tú** | **Classifier, Workers & Dashboard Lead** *(Mức độ trung bình)* | - **Midterm:** Chạy Ablation Study (so sánh Optimizers, Dropout, BatchNorm trên code NumPy), xuất Learning Curves & Confusion Matrix; đóng gói `requirements.txt`, `README.md`.<br>- **Final:** Train & so sánh mô hình tầng 2 (`Custom CNN` vs `MobileNetV2/EfficientNet-B0` bằng TensorFlow/Keras) + trực quan hóa `Grad-CAM`; viết RabbitMQ Workers (Telegram Bot + WebSocket + Audit DB Logger) và Admin Dashboard. | - `final_system/ai_core/training/`<br>- `final_system/workers/`<br>- `final_system/dashboard/` |
| **Tuấn** | **Data Pipeline & Testing Lead** *(Làm Data & Thực nghiệm)* | - **Midterm:** Quay video 1080p tại 6–8 phòng học Phenikaa (đủ 4 kịch bản), viết script cắt frame/lọc ảnh mờ/cắt 2s cuối, chia tập cứng theo phòng (`train/val` vs `test`), gán nhãn Roboflow, crop ~750 ảnh đèn, chạy thí nghiệm đối chứng OpenCV Brightness Threshold (Hard Negatives).<br>- **Final:** Bổ sung data hard-negative nếu model đoán sai, stress-test thực địa tại giảng đường, biên tập Báo cáo/Slide/Video demo. | - `data/` (script xử lý local)<br>- `midterm_scratch/experiments/`<br>- `docs/` |

---

## 2. Quy tắc Git Sống còn (Đọc kỹ trước khi gõ lệnh)

1. **TUYỆT ĐỐI KHÔNG code trực tiếp trên `main` và `dev`:**
   - `main`: Nhánh **nộp bài cho thầy**, luôn chạy được 100%. **Chỉ Kiên mới được merge vào `main`**.
   - `dev`: Nhánh **ghép code chung** của cả 3 người.
   - Code của ai thì tách nhánh riêng (`feat/tuan-...`, `feat/tu-...`, `feat/kien-...`) từ `dev`.
2. **KHÔNG đẩy dữ liệu nặng và mật khẩu lên Git:**
   - File `.gitignore` đã tự chặn ảnh, video (`.mp4`), weights (`.pt`, `.onnx`, `.keras`, `.h5`), database (`.db`) và file `.env`.
   - **Không dùng** `git add -f` để ép đẩy ảnh/video lên GitHub (dataset & weights dùng chung qua Google Drive của nhóm).
   - **Không sửa** trực tiếp file chứa token Telegram thật rồi commit; chỉ sửa `.env` ở máy mình (tạo từ `.env.example`).
3. **Luôn kéo code mới (`git pull origin dev`) trước khi tách nhánh mới.**

---

## 3. Hướng dẫn Git từng bước cho Tuấn & Tú

> Mở **Terminal** trong VS Code (`Ctrl + ~`) hoặc **PowerShell** tại thư mục dự án để gõ các lệnh dưới đây.

### Bước 1: Lần đầu tiên lấy code về máy (chỉ làm 1 lần)

```powershell
# 1. Tải repo về máy
git clone https://github.com/Sololzy/DL_Final_PKA.git
cd DL_Final_PKA

# 2. Khai báo tên và email Git (thay bằng thông tin của bạn)
git config user.name "Tuan"
git config user.email "email_cua_ban@gmail.com"

# 3. Chuyển sang nhánh dev (BẮT BUỘC)
git checkout dev
```

*(Thiết lập môi trường Python ảo để code không bị xung đột thư viện giữa các máy):*
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
copy .env.example .env
```

---

### Bước 2: Tách nhánh cá nhân trước khi bắt đầu một nhiệm vụ mới

**Quy ước đặt tên nhánh:** `feat/<ten>-<cong-viec>` (viết thường, không dấu, nối bằng dấu `-`).
- **Ví dụ của Tuấn:** `feat/tuan-cut-frames`, `feat/tuan-opencv-baseline`, `feat/tuan-docs-midterm`
- **Ví dụ của Tú:** `feat/tu-ablation-study`, `feat/tu-cnn-gradcam`, `feat/tu-workers-dashboard`

**Lệnh thực hiện:**
```powershell
# 1. Quay về dev và kéo code mới nhất của cả nhóm
git checkout dev
git pull origin dev

# 2. Tạo và nhảy sang nhánh cá nhân mới của bạn
git checkout -b feat/tuan-cut-frames
```
> Kiểm tra chắc chắn bạn đang ở nhánh cá nhân bằng lệnh `git branch` (dấu `*` nằm ở nhánh `feat/...` là đúng).

---

### Bước 3: Code xong và đẩy lên GitHub

Sau khi viết code hoặc thêm script xong, chạy lần lượt 4 lệnh sau:

```powershell
# 1. Kiểm tra xem mình đã sửa/tạo những file nào (đảm bảo không dính file rác hay ảnh nặng)
git status

# 2. Thêm các file bạn muốn lưu (hoặc dùng `git add .` nếu git status đã sạch)
git add .

# 3. Lưu lại lịch sử với mô tả ngắn gọn, rõ ràng
git commit -m "feat(data): add script to extract and filter blur frames"

# 4. Đẩy nhánh cá nhân lên GitHub
git push -u origin feat/tuan-cut-frames
```
*(Những lần push tiếp theo trên cùng nhánh đó, bạn chỉ cần gõ `git push`).*

---

### Bước 4: Gửi Pull Request (PR) để Kiên duyệt gộp vào `dev`

1. Truy cập link GitHub: `https://github.com/Sololzy/DL_Final_PKA`
2. Sẽ thấy nút màu xanh **"Compare & pull request"** cho nhánh bạn vừa push → bấm vào đó.
3. Kiểm tra kỹ mục **base** và **compare**:
   - `base: dev` $\leftarrow$ `compare: feat/tuan-cut-frames` *(Lưu ý: chọn `base` là **`dev`**, KHÔNG chọn `main`)*.
4. Ghi ngắn gọn bạn đã làm gì và bấm **"Create pull request"**.
5. Nhắn Kiên vào review và merge vào `dev`.

---

### Bước 5: Lấy code mới của đồng đội về nhánh mình

Khi thấy Kiên báo đã merge code mới của người khác vào `dev`, bạn cập nhật về máy như sau:

```powershell
# Nếu đang ở nhánh cá nhân muốn cập nhật dev vào:
git checkout dev
git pull origin dev
git checkout feat/tu-cnn-gradcam
git merge dev
```

---

## 4. Quy trình dành riêng cho Kiên (Leader)

### A. Khi code phần của mình
Vẫn tách nhánh từ `dev` (`feat/kien-numpy-scratch`, `feat/kien-yolo-onnx`, `feat/kien-zone-temporal`) và tạo PR vào `dev` để giữ lịch sử Git sạch sẽ.

### B. Khi duyệt PR của Tuấn và Tú vào `dev`
1. Kiểm tra trên GitHub tab **Files changed**: đảm bảo không có file rác, file weights, ảnh dataset hay `.env` lọt vào.
2. Merge PR vào `dev` (nên chọn **Squash and merge** hoặc **Merge pull request**).

### C. Khi chốt mốc nộp bài (Chỉ Kiên thực hiện: `dev` $\rightarrow$ `main`)
Sau khi cả nhóm test chạy mượt toàn bộ trên nhánh `dev` ở cuối Tuần 4 (Midterm) và cuối Tuần 8 (Final):

```powershell
git checkout main
git pull origin main
git merge dev
git push origin main

# Gắn thẻ phiên bản (Tag) để lưu mốc nộp bài
git tag -a v1.0-midterm -m "Midterm submission: NumPy scratch + Hard Negatives"
git push origin v1.0-midterm
```

---

## 5. Xử lý nhanh các sự cố Git người mới hay gặp

1. **Lỡ code trực tiếp trên nhánh `main` hoặc `dev` (chưa commit):**
   ```powershell
   # Chuyển toàn bộ code đang sửa sang một nhánh mới mà không mất gì
   git checkout -b feat/tuan-sua-nham
   ```
2. **Gõ `git push` bị báo lỗi `rejected (fetch first)`:**
   - Do trên GitHub nhánh đó có commit mới hơn máy bạn. Gõ `git pull --rebase origin <ten-nhanh>` rồi `git push` lại.
3. **Muốn bỏ toàn bộ thay đổi chưa commit của 1 file vì lỡ sửa hỏng:**
   ```powershell
   git checkout -- <duong-dan-file>
   ```
4. **Cần chuyển nhánh gấp nhưng chưa muốn commit code đang dở:**
   ```powershell
   git stash          # Cất tạm code đang dở
   git checkout dev   # Chuyển nhánh khác
   # ... sau này quay lại nhánh cũ thì lấy lại:
   git stash pop
   ```
