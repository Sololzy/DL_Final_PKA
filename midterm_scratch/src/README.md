# Mạng Nơ-ron Thuần NumPy (Midterm Core — Kiên)

Thư viện mạng nơ-ron thuần NumPy (không dùng PyTorch/TensorFlow/Keras) dành cho bài toán phân loại trạng thái đèn `ON` (`1`) / `OFF` (`0`), tương thích trực tiếp với gói dữ liệu `cnn_train_val_851.zip` của Tuấn (`train/ON`, `train/OFF`, `val/ON`, `val/OFF`).

## Các thành phần chính

- `layers.py`: `Linear` (He/Xavier init), `ReLU`, `Sigmoid`, `Tanh`, `BatchNorm1D`, `Dropout` (Inverted), `BCEWithLogitsLoss`.
- `optimizers.py`: `SGD`, `Momentum`, `RMSProp`, `Adam`.
- `network.py`: `NeuralNetwork` hỗ trợ Shallow/Deep NN, bật/tắt `use_batchnorm`, `dropout_rate`, `l2_lambda`, lưu/tải trọng số `.npz`.
- `data_loader.py`: đọc thư mục ảnh `ON`/`OFF`, `Standardizer` fit riêng trên tập `train` (chống data leakage).
- `metrics.py`: tính `TN, FP, FN, TP, accuracy, precision, recall, f1, false_positive_rate` cùng chuẩn với [OPENCV_BASELINE.md](../../docs/midterm/OPENCV_BASELINE.md).
- `trainer.py` & `train_cli.py`: vòng lặp huấn luyện mini-batch, xuất `results.json` và `weights.npz` phục vụ Ablation Study của Tú.

## Chạy huấn luyện (ví dụ cho Ablation Study)

```powershell
# Shallow NN + Adam
python -m midterm_scratch.src.train_cli --data-dir data/cnn_train_val_851 --hidden 64 --optimizer adam --lr 0.001 --epochs 50 --output midterm_scratch/outputs/shallow_adam

# Deep NN + BatchNorm + Dropout + L2 + Adam
python -m midterm_scratch.src.train_cli --data-dir data/cnn_train_val_851 --hidden 128 64 32 --batchnorm --dropout 0.2 --l2 0.001 --optimizer adam --lr 0.001 --epochs 50 --output midterm_scratch/outputs/deep_bn_drop_l2_adam
```

## Chạy kiểm thử & Gradient Check

```powershell
python -m unittest discover -s midterm_scratch/src -p "test_*.py" -v
```
