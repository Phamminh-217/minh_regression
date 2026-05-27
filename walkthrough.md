# 📖 Tổng hợp hệ thống — Indoor Markerless Visual Localization (Deep Learning Based)

> **Dự án**: Dự đoán vị trí 6-DOF (X, Y, Z, Roll, Pitch, Yaw) của camera từ ảnh RGB trong môi trường indoor, không sử dụng marker, dựa hoàn toàn vào Deep Learning.

---

## 1. Tổng quan dự án

### Mục tiêu
Xây dựng một pipeline hoàn chỉnh **end-to-end** để huấn luyện mô hình neural network dự đoán **pose 6-DOF** (6 bậc tự do) của camera từ một ảnh RGB đầu vào. Hệ thống hoạt động qua **5 bước tuần tự**:

```
Thu thập dữ liệu → Tiền xử lý → Xây dựng Dataset → Huấn luyện → Đánh giá
```

### Bộ dữ liệu
- **Nguồn**: Microsoft 7-Scenes — tập **Chess** (đã chuyển đổi về format chuẩn của dự án)
- **Số lượng**: **6001 ảnh** RGB kèm ground truth pose
- **Format pose**: `filename, tx, ty, tz, rx, ry, rz` (mét + radian)
- **Chia tập dữ liệu** (theo thời gian, **không shuffle** để tránh data leakage):

| Tập | Tỷ lệ | Số lượng |
|-----|--------|----------|
| Train | 70% | 4200 |
| Val | 15% | 900 |
| Test | 15% | 900 |

---

## 2. Cấu trúc thư mục dự án

```
regression_model/
│
├── AGENTS.md                           ← Quy tắc bắt buộc cho AI agent
├── README.md                           ← Tài liệu chi tiết dự án
├── SKILL.md                            ← Tài liệu kỹ năng
├── requirements.txt                    ← Danh sách thư viện Python
├── .gitignore                          ← Bỏ qua dataset lớn, model weights
├── convert_7scenes_chess.py            ← Script chuyển đổi dữ liệu 7-Scenes
│
├── configs/
│   └── default.yaml                    ← TẤT CẢ hyperparameters tập trung tại đây
│
├── data/
│   ├── raw/                            ← Dữ liệu gốc (CHỈ ĐỌC, KHÔNG ghi đè)
│   │   ├── images/                     ← 6001 ảnh RGB (img_000001.jpg → img_006001.jpg)
│   │   ├── poses.csv                   ← Ground truth 6-DOF (filename, tx, ty, tz, rx, ry, rz)
│   │   └── splits/                     ← CSV chia tập train/val/test
│   │       ├── train.csv
│   │       ├── val.csv
│   │       └── test.csv
│   └── processed/                      ← Dữ liệu sau tiền xử lý (optional)
│
├── src/                                ← SOURCE CODE CHÍNH
│   ├── __init__.py
│   ├── preprocessing/                  ← Bước 2: Tiền xử lý ảnh
│   │   ├── __init__.py
│   │   ├── lighting.py                 ← CLAHE + Gamma Correction
│   │   └── transforms.py              ← Resize + Normalize + Augmentation
│   ├── dataset/                        ← Bước 3: Dataset & DataLoader
│   │   ├── __init__.py
│   │   └── pose_dataset.py            ← PoseDataset (PyTorch Dataset)
│   ├── models/                         ← Bước 4: Kiến trúc mạng
│   │   ├── __init__.py
│   │   └── pose_net.py                ← PoseNet (MobileNetV2 + Regression Head)
│   ├── training/                       ← Bước 4: Training loop
│   │   ├── __init__.py
│   │   ├── losses.py                  ← PoseLoss (beta * L_trans + L_rot)
│   │   └── trainer.py                 ← Trainer (vòng lặp huấn luyện)
│   └── evaluation/                     ← Bước 5: Đánh giá
│       ├── __init__.py
│       ├── metrics.py                 ← MAE, RMSE, ATE + Inference
│       └── visualize.py               ← Vẽ trajectory 2D
│
├── scripts/                            ← SCRIPTS THỰC THI
│   ├── preprocess.py                   ← Chạy tiền xử lý toàn bộ dataset
│   ├── test_dataset.py                 ← Kiểm thử nhanh PoseDataset
│   ├── train.py                        ← Script huấn luyện chính
│   └── evaluate.py                     ← Script đánh giá & visualize
│
├── checkpoints/                        ← Model weights (trong .gitignore)
│   ├── best_model.pth                  ← Checkpoint tốt nhất (val_loss thấp nhất)
│   ├── last_model.pth                  ← Checkpoint cuối cùng
│   └── pose_stats.json                 ← Thống kê chuẩn hóa pose (BẮT BUỘC cho inference)
│
├── outputs/
│   ├── logs/                           ← TensorBoard event files
│   ├── plots/
│   │   └── trajectory_2d.png          ← Biểu đồ quỹ đạo GT vs Predicted
│   └── results/
│       ├── metrics.json               ← Chỉ số đánh giá định lượng
│       └── predictions_vs_gt.csv      ← Bảng đối chiếu chi tiết từng frame
│
└── notebooks/                          ← Jupyter notebooks (phân tích, demo)
```

---

## 3. Chi tiết từng bước Pipeline

### Bước 1 — Thu thập & Chuyển đổi dữ liệu

**File**: [convert_7scenes_chess.py](file:///home/minh/regression_model/convert_7scenes_chess.py)

- Đọc dữ liệu từ bộ Microsoft 7-Scenes Chess (gồm nhiều sequence con `seq-XX`)
- Chuyển đổi ma trận pose 4×4 (homogeneous transformation) sang format 6-DOF: `tx, ty, tz, rx, ry, rz`
- Đặt tên ảnh tuần tự (`img_000001.jpg`, ...) và xuất ra `data/raw/poses.csv`
- **Kết quả**: 6001 ảnh + `poses.csv` chuẩn

---

### Bước 2 — Tiền xử lý ảnh

Pipeline tiền xử lý tuân theo **thứ tự cố định** (AGENTS.md §3.1):

```
BGR → CLAHE (kênh L trong LAB) → Gamma → RGB → Resize → Normalize
```

#### [lighting.py](file:///home/minh/regression_model/src/preprocessing/lighting.py)

| Hàm | Mục đích | Chi tiết |
|-----|----------|---------|
| `apply_clahe()` | Cân bằng sáng cục bộ | Chỉ áp dụng trên kênh L của không gian màu LAB — tránh làm lệch màu |
| `apply_gamma_correction()` | Hiệu chỉnh sáng toàn cục | γ < 1 → sáng lên; γ > 1 → tối đi; γ = 1 → không đổi |
| `preprocess_image()` | Pipeline tổng hợp | Gọi CLAHE + Gamma tuần tự |

#### [transforms.py](file:///home/minh/regression_model/src/preprocessing/transforms.py)

| Hàm | Dùng cho | Các bước |
|-----|----------|---------|
| `get_train_transforms()` | Train | Resize(224) → ColorJitter (pose-safe) → ToTensor → Normalize (ImageNet) |
| `get_val_transforms()` | Val/Test | Resize(224) → ToTensor → Normalize (ImageNet) |

> [!IMPORTANT]
> **Normalize bắt buộc dùng ImageNet mean/std** vì backbone pretrained trên ImageNet:
> - Mean: `[0.485, 0.456, 0.406]`
> - Std: `[0.229, 0.224, 0.225]`

> [!WARNING]
> **Augmentation bị cấm** nếu ảnh hưởng đến pose: Không được dùng `RandomHorizontalFlip`, `RandomRotation`, `RandomCrop`. Chỉ được dùng `ColorJitter` (thay đổi màu sắc, không thay đổi hình học).

---

### Bước 3 — Xây dựng Dataset & DataLoader

#### [pose_dataset.py](file:///home/minh/regression_model/src/dataset/pose_dataset.py) — Class `PoseDataset`

Đây là lớp kế thừa `torch.utils.data.Dataset` của PyTorch, thực hiện:

1. **Đọc CSV** (`poses.csv` hoặc split CSV) để lấy danh sách `(filename, 6-DOF pose)`
2. **Load ảnh** từ `data/raw/images/` bằng OpenCV (`cv2.imread`)
3. **Tiền xử lý** ảnh on-the-fly: CLAHE → Gamma → BGR→RGB → PIL
4. **Áp dụng transforms**: Resize → (ColorJitter nếu train) → ToTensor → Normalize
5. **Chuẩn hóa pose**: `pose_normalized = (pose - mean) / std`

**Chuẩn hóa pose** là bắt buộc vì translation (mét) và rotation (radian) có scale rất khác nhau:
- **Train set**: Tự tính `mean` và `std` từ dữ liệu train
- **Val/Test set**: **PHẢI** sử dụng cùng `mean/std` từ train set (tránh data leakage)

Thống kê chuẩn hóa đã tính được (từ [pose_stats.json](file:///home/minh/regression_model/checkpoints/pose_stats.json)):

| | tx | ty | tz | rx | ry | rz |
|---|---|---|---|---|---|---|
| **Mean** | 0.3926 | -0.7736 | 0.3415 | -0.3473 | -0.3581 | -0.1232 |
| **Std** | 0.6008 | 0.1771 | 0.5295 | 0.2697 | 0.5499 | 0.2886 |

---

### Bước 4 — Huấn luyện mô hình

#### Kiến trúc mạng — [pose_net.py](file:///home/minh/regression_model/src/models/pose_net.py)

```mermaid
flowchart TD
    A["Ảnh RGB<br/>(B, 3, 224, 224)"] --> B["MobileNetV2 Backbone<br/>(pretrained ImageNet)<br/>70% layers frozen"]
    B --> C["Feature Maps<br/>(B, 1280, 7, 7)"]
    C --> D["AdaptiveAvgPool2d<br/>(B, 1280, 1, 1)"]
    D --> E["Flatten<br/>(B, 1280)"]
    E --> F["Dropout (p=0.5)"]
    F --> G["Linear(1280 → 256)<br/>+ ReLU"]
    G --> H["Linear(256 → 6)"]
    H --> I["Pose Output<br/>(B, 6)"]
```

| Thông số | Giá trị |
|----------|---------|
| Backbone | MobileNetV2 (pretrained ImageNet) |
| Freeze | 70% layers đầu |
| Feature dim | 1280 |
| Hidden dim | 256 |
| Output dim | 6 (tx, ty, tz, rx, ry, rz) |
| Dropout | 0.5 |
| Trainable params | ~30% tổng tham số |

#### Hàm Loss — [losses.py](file:///home/minh/regression_model/src/training/losses.py)

```
total_loss = β × MSE(pred_translation, gt_translation) + MSE(pred_rotation, gt_rotation)
```

- **β = 500.0** (từ PoseNet paper) — cân bằng contribution giữa translation và rotation
- Translation: cột `[:3]` → tx, ty, tz
- Rotation: cột `[3:]` → rx, ry, rz

#### Training Loop — [trainer.py](file:///home/minh/regression_model/src/training/trainer.py)

Class `Trainer` quản lý toàn bộ vòng lặp huấn luyện:

| Tính năng | Chi tiết |
|-----------|---------|
| Optimizer | Adam (lr=0.0001, weight_decay=0.0001) |
| LR Scheduler | ReduceLROnPlateau (patience=5, factor=0.5) |
| Gradient Clipping | max_norm=1.0 (bắt buộc — AGENTS.md §5.2) |
| Early Stopping | patience=15 epochs |
| Checkpoint | Lưu cả `best_model.pth` và `last_model.pth` mỗi epoch |
| Logging | TensorBoard: Loss/train, Loss/val, Loss_translation, Loss_rotation, LR |
| Device | Cấu hình qua `default.yaml` → hỗ trợ `"cpu"`, `"cuda"`, `"gpu"` |

#### Script điều phối — [train.py](file:///home/minh/regression_model/scripts/train.py)

Luồng thực thi khi chạy `python3 scripts/train.py`:

1. Load config từ `configs/default.yaml`
2. Set seed (42) cho reproducibility
3. Validation check dữ liệu (không ảnh thiếu, không NaN)
4. Chia CSV → `train.csv`, `val.csv`, `test.csv` (70/15/15, không shuffle)
5. Tạo `PoseDataset` và `DataLoader` cho train/val/test
6. Lưu `pose_stats.json` (bắt buộc cho inference sau này)
7. Khởi tạo `PoseNet` + `PoseLoss` + `Trainer`
8. Gọi `Trainer.fit()` để bắt đầu huấn luyện

---

### Bước 5 — Đánh giá mô hình

#### Metrics — [metrics.py](file:///home/minh/regression_model/src/evaluation/metrics.py)

| Hàm | Mục đích |
|-----|----------|
| `inference_on_dataset()` | Chạy model trên DataLoader, denormalize prediction bằng `pose_stats.json` |
| `compute_pose_errors()` | Tính MAE, RMSE cho mỗi trục + ATE (Absolute Trajectory Error) |

**Denormalize**: `pose_real = pose_normalized × std + mean`

#### Visualization — [visualize.py](file:///home/minh/regression_model/src/evaluation/visualize.py)

| Hàm | Output |
|-----|--------|
| `plot_trajectory_2d()` | Biểu đồ gồm 2 panel: (1) Top-down view X-Z so sánh GT vs Predicted, (2) ATE per frame |

#### Script đánh giá — [evaluate.py](file:///home/minh/regression_model/scripts/evaluate.py)

Luồng thực thi khi chạy `python3 scripts/evaluate.py`:

1. Load config + `pose_stats.json`
2. Tạo test DataLoader (900 samples)
3. Load `best_model.pth` (epoch 26, val_loss=40.9919)
4. Chạy inference trên test set → denormalize
5. Tính metrics → lưu `outputs/results/metrics.json`
6. Vẽ trajectory → lưu `outputs/plots/trajectory_2d.png`
7. Xuất CSV đối chiếu → lưu `outputs/results/predictions_vs_gt.csv`
8. In báo cáo và kiểm tra ngưỡng AGENTS.md §6.3

---

## 4. Cấu hình hệ thống — [default.yaml](file:///home/minh/regression_model/configs/default.yaml)

Mọi hyperparameter đều được tập trung tại một file duy nhất, không hardcode trong code:

```yaml
# === Data ===
data_dir:    "data/raw"
batch_size:  32
num_workers: 4

# === Model ===
backbone:     "mobilenet_v2"
dropout_rate: 0.5

# === Training ===
num_epochs:          100
lr:                  0.0001
weight_decay:        0.0001
early_stop_patience: 15
beta_loss:           500.0    # Cân bằng translation vs rotation loss
device: "cuda"               # "cpu", "cuda", hoặc "gpu" (alias cho cuda)

# === Preprocessing ===
use_clahe:   true
clahe_clip:  2.0
gamma:       1.0

# === Checkpoints ===
checkpoint_dir: "checkpoints"
log_dir:        "outputs/logs"

# === Seed ===
seed: 42
```

---

## 5. Kết quả huấn luyện

### Quá trình training

| Thông tin | Giá trị |
|-----------|---------|
| Max epochs | 100 |
| Epoch dừng (early stopping) | 41 |
| Best epoch | 26 |
| Best val loss | 40.9919 |
| Train loss cuối | 4.2065 |
| LR cuối | 1.25e-05 |
| Thời gian/epoch | ~18.9s |
| Device | CUDA (GPU) |

### Kết quả đánh giá trên tập Test (900 samples)

#### Translation Errors (mét)

| Metric | tx | ty | tz |
|--------|-----|-----|-----|
| **MAE** | 0.1244 m | 0.1205 m | 0.1080 m |
| **RMSE** | 0.1842 m | 0.1583 m | 0.1605 m |

#### Rotation Errors (radian)

| Metric | rx | ry | rz |
|--------|-----|-----|-----|
| **MAE** | 0.1864 rad (~10.6°) | 0.1417 rad (~8.1°) | 0.1547 rad (~8.8°) |
| **RMSE** | 0.2256 rad | 0.1761 rad | 0.2164 rad |

#### Absolute Trajectory Error (ATE)

| Metric | Giá trị |
|--------|---------|
| **ATE Mean** | **0.2464 m** |
| ATE Std | 0.1550 m |
| ATE Max | 0.7590 m |

### Kiểm tra ngưỡng chấp nhận (AGENTS.md §6.3)

| Chỉ số | Kết quả | Ngưỡng chấp nhận | Ngưỡng tốt | Trạng thái |
|--------|---------|-------------------|------------|------------|
| ATE mean | 0.2464 m | < 0.3 m | < 0.1 m | **✓ ĐẠT** |
| MAE rx | 0.1864 rad | < 0.2 rad | < 0.1 rad | **✓ ĐẠT** |
| MAE ry | 0.1417 rad | < 0.2 rad | < 0.1 rad | **✓ ĐẠT** |
| MAE rz | 0.1547 rad | < 0.2 rad | < 0.1 rad | **✓ ĐẠT** |

> [!NOTE]
> Hệ thống **VƯỢT QUA TẤT CẢ** ngưỡng chấp nhận nhưng chưa đạt ngưỡng "tốt". Có thể cải thiện thêm bằng cách tối ưu hyperparameter, tăng dữ liệu, hoặc nâng cấp backbone theo lộ trình phát triển.

### Biểu đồ quỹ đạo

![Trajectory 2D — Ground Truth vs Predicted](/home/minh/.gemini/antigravity-ide/brain/b88ccaca-930a-45ec-9997-4286b542a754/trajectory_2d.png)

---

## 6. Các file đầu ra quan trọng

| File | Đường dẫn | Mô tả |
|------|-----------|-------|
| Best model | `checkpoints/best_model.pth` | Weights tốt nhất (epoch 26) — dùng cho inference |
| Last model | `checkpoints/last_model.pth` | Weights cuối cùng (epoch 41) — dùng để resume training |
| Pose stats | `checkpoints/pose_stats.json` | Mean/std chuẩn hóa — **BẮT BUỘC** cho inference |
| Metrics | `outputs/results/metrics.json` | Tất cả chỉ số đánh giá định lượng |
| Comparison CSV | `outputs/results/predictions_vs_gt.csv` | Bảng đối chiếu pred vs gt từng frame (900 dòng) |
| Trajectory plot | `outputs/plots/trajectory_2d.png` | Biểu đồ quỹ đạo 2D + ATE per frame |
| TensorBoard logs | `outputs/logs/` | Training curves (mở bằng `tensorboard --logdir outputs/logs`) |

---

## 7. Hướng dẫn chạy hệ thống

### Cài đặt môi trường
```bash
cd regression_model
pip install -r requirements.txt
```

### Huấn luyện mô hình
```bash
python3 scripts/train.py
```

### Đánh giá mô hình
```bash
python3 scripts/evaluate.py
```

### Xem training curves
```bash
tensorboard --logdir outputs/logs
```

### Chuyển đổi thiết bị (CPU/GPU)
Chỉnh sửa `configs/default.yaml`:
```yaml
device: "cpu"    # hoặc "cuda" / "gpu"
```

---

## 8. Quy tắc hệ thống (tóm tắt từ AGENTS.md)

| Quy tắc | Nội dung |
|---------|---------|
| Backbone | MobileNetV2 — không tự ý thay đổi |
| Preprocessing | BGR → CLAHE (L channel) → Gamma → RGB → Resize → Normalize |
| Augmentation | Chỉ ColorJitter — cấm flip, rotate, crop |
| Data split | 70/15/15 theo thời gian — KHÔNG shuffle |
| Pose normalization | Mean/std chỉ tính từ train set |
| Gradient clipping | max_norm=1.0 (bắt buộc) |
| Early stopping | patience=15 epochs |
| Checkpoints | Luôn lưu cả best và last |
| Pose format | `filename, tx, ty, tz, rx, ry, rz` — mét + radian |
| `data/raw/` | CHỈ ĐỌC — không ghi đè |
| Magic numbers | KHÔNG dùng — mọi thứ qua config hoặc constants |

---

## 9. Lộ trình phát triển

| Giai đoạn | Mục tiêu | Trạng thái |
|-----------|----------|-----------|
| **v0.1** | Pipeline chạy được end-to-end | ✅ HOÀN THÀNH |
| v0.2 | Cải thiện preprocessing | 🔲 Chưa bắt đầu |
| v0.3 | Tăng chất lượng ground truth | 🔲 Chưa bắt đầu |
| v0.4 | Thử ResNet34 backbone | 🔲 Chưa bắt đầu |
| v1.0 | Tích hợp temporal (LSTM) | 🔲 Chưa bắt đầu |
