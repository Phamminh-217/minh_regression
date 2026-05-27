# 📜 AGENTS.md — Quy tắc bắt buộc cho AI làm việc trong dự án này

> File này dành cho **mọi AI agent** được giao làm việc trong project.  
> Đọc toàn bộ file này TRƯỚC KHI làm bất cứ điều gì.  
> Không tuân thủ = kết quả sai hướng, gây mất công sức cho toàn bộ dự án.

---

## 0. Hiểu dự án trước khi làm

**Tên dự án**: Indoor Markerless Visual Localization — Deep Learning Based  
**Mục tiêu**: Dự đoán 6-DOF pose (X, Y, Z, Roll, Pitch, Yaw) từ ảnh RGB trong môi trường indoor, không dùng marker, không yêu cầu realtime.  
**Tài liệu gốc**: Đọc `README.md` trước khi nhận bất kỳ task nào.  
**Ngôn ngữ giao tiếp với người dùng**: **Tiếng Việt**.  
**Ngôn ngữ code, comment, docstring**: **Tiếng Anh**.

---

## 1. Quy tắc tuyệt đối — KHÔNG được vi phạm

### 1.1 Không tự ý thay đổi kiến trúc hệ thống
- Pipeline gồm 5 bước cố định: **Thu thập → Tiền xử lý → Dataset → Training → Đánh giá**
- Không được thêm bước mới, bỏ bước cũ, hoặc đảo thứ tự mà không có yêu cầu rõ ràng từ người dùng
- Nếu thấy cần thay đổi kiến trúc → **báo cáo lý do trước, chờ xác nhận, sau đó mới làm**

### 1.2 Không thay backbone mà không được yêu cầu
- Backbone hiện tại: **MobileNetV2** — đây là lựa chọn có chủ đích (nhẹ, ổn định)
- Không tự ý đổi sang ResNet, EfficientNet, ViT, hoặc bất kỳ backbone nào khác
- Lộ trình nâng cấp backbone đã có trong README, AI không được tự quyết định

### 1.3 Không tự ý thêm dependency mới
- Trước khi `import` một thư viện mới, kiểm tra `requirements.txt`
- Nếu cần thư viện mới → đề xuất lý do → chờ xác nhận → thêm vào `requirements.txt` cùng lúc với code

### 1.4 Không xử lý dữ liệu ngoài thư mục quy định
```
data/raw/        ← Chỉ đọc, KHÔNG ghi đè
data/processed/  ← Được ghi
checkpoints/     ← Chỉ lưu .pth, không lưu gì khác
outputs/         ← Lưu logs, plots, results
```
- Không tạo file dữ liệu nằm ngoài các thư mục trên
- Không xóa file trong `data/raw/` dù bất kỳ lý do gì

### 1.5 Không tự ý thay đổi format của poses.csv
- Format chuẩn là cố định: `filename, tx, ty, tz, rx, ry, rz`
- Đơn vị cố định: translation = **mét**, rotation = **radian**
- Không chuyển đổi sang degree, quaternion, hoặc format khác mà không có yêu cầu

---

## 2. Quy tắc về code

### 2.1 Cấu trúc file
- Mỗi file `.py` phải có docstring đầu file mô tả chức năng
- Mỗi function phải có docstring ghi rõ: **INPUT**, **OUTPUT**, **CẦN ĐẠT**
- Không viết function dài hơn 80 dòng — tách ra nếu cần

### 2.2 Đặt tên
| Loại | Convention | Ví dụ |
|---|---|---|
| File | snake_case | `pose_dataset.py` |
| Class | PascalCase | `PoseDataset` |
| Function/Variable | snake_case | `apply_clahe()` |
| Hằng số | UPPER_SNAKE | `IMAGENET_MEAN` |
| Tensor shape | Comment rõ | `# (B, 3, 224, 224)` |

### 2.3 Bắt buộc comment shape của tensor
```python
# ✅ ĐÚNG
features = self.features(x)           # (B, 1280, 7, 7)
features = self.avgpool(features)      # (B, 1280, 1, 1)
features = torch.flatten(features, 1) # (B, 1280)

# ❌ SAI — không có comment shape
features = self.features(x)
features = self.avgpool(features)
features = torch.flatten(features, 1)
```

### 2.4 Không dùng magic number
```python
# ❌ SAI
nn.Linear(1280, 256)
transforms.Resize((224, 224))

# ✅ ĐÚNG — dùng hằng số hoặc config
FEATURE_DIM = 1280
HIDDEN_DIM  = 256
INPUT_SIZE  = 224

nn.Linear(FEATURE_DIM, HIDDEN_DIM)
transforms.Resize((INPUT_SIZE, INPUT_SIZE))
```

### 2.5 Mọi hyperparameter phải đi qua config
- Không hardcode `lr=0.0001`, `batch_size=32`, `beta=500` trong code
- Tất cả phải đọc từ `configs/default.yaml`
- Chỉ exception: các hằng số kỹ thuật không thay đổi (ví dụ: `IMAGENET_MEAN`)

### 2.6 Error handling bắt buộc tại các điểm quan trọng
```python
# Bắt buộc tại: đọc ảnh, đọc CSV, load checkpoint
img = cv2.imread(str(img_path))
if img is None:
    raise FileNotFoundError(f"Không tìm thấy ảnh: {img_path}")
```

---

## 3. Quy tắc về preprocessing

### 3.1 Thứ tự xử lý KHÔNG được đảo
```
BGR → CLAHE (kênh L trong LAB) → Gamma → RGB → Resize → Normalize
```

### 3.2 CLAHE chỉ áp dụng trên kênh L của LAB
- Không áp dụng CLAHE trực tiếp trên BGR hoặc Grayscale
- Lý do: áp dụng sai kênh sẽ làm lệch màu sắc, ảnh hưởng đến feature extraction

### 3.3 Normalize bắt buộc dùng ImageNet mean/std
```python
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
```
- Không tự ý dùng mean/std tự tính từ dataset
- Lý do: backbone pretrained trên ImageNet, phải dùng cùng distribution

### 3.4 Augmentation bị cấm làm thay đổi pose
```python
# ❌ TUYỆT ĐỐI CẤM — làm sai ground truth
T.RandomHorizontalFlip()
T.RandomRotation(degrees=30)
T.RandomCrop(size=200)

# ✅ CHỈ DÙNG augmentation không ảnh hưởng pose
T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1)
```

---

## 4. Quy tắc về dữ liệu và ground truth

### 4.1 Pose normalization — bắt buộc và nhất quán
- **Mean và std phải được tính từ training set DUY NHẤT**
- Val và test phải dùng **cùng** mean/std từ training set
- Lưu `pose_stats` ra file sau khi train để dùng lại khi inference

```python
# Lưu khi train xong
import json
with open("checkpoints/pose_stats.json", "w") as f:
    json.dump({
        "mean": pose_stats["mean"].tolist(),
        "std":  pose_stats["std"].tolist()
    }, f)

# Load khi inference
with open("checkpoints/pose_stats.json") as f:
    pose_stats = json.load(f)
```

### 4.2 Không shuffle khi chia train/val/test
- Dataset là chuỗi thời gian — phải chia theo **thứ tự thời gian**
- Train = 70% đầu, Val = 15% giữa, Test = 15% cuối
- Random shuffle sẽ gây **data leakage** (future frames vào training set)

### 4.3 Kiểm tra dataset trước khi train
Trước mỗi lần train, bắt buộc chạy validation check:
- Không có ảnh thiếu
- Không có NaN trong poses.csv
- Phân bố pose không bị lệch quá lớn (std của từng axis không bằng 0)

---

## 5. Quy tắc về training

### 5.1 Không train lại từ đầu nếu không cần thiết
- Nếu đang fine-tune hoặc thử nghiệm nhỏ → load `last_model.pth` và tiếp tục
- Chỉ train từ đầu khi: thay đổi kiến trúc, thay đổi dataset lớn, hoặc có yêu cầu rõ ràng

### 5.2 Gradient clipping là bắt buộc
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```
- Không được bỏ dòng này — đặc biệt quan trọng khi train PoseNet

### 5.3 Luôn lưu cả best và last checkpoint
```
checkpoints/best_model.pth   ← Val loss thấp nhất
checkpoints/last_model.pth   ← Epoch cuối cùng
```

### 5.4 Log đầy đủ mỗi epoch
Mỗi epoch phải log ít nhất:
- `Loss/train` và `Loss/val` lên TensorBoard
- `Loss_translation` và `Loss_rotation` riêng biệt
- Learning rate hiện tại

### 5.5 Early stopping là bắt buộc
- Không để training chạy đến hết `num_epochs` nếu val loss không cải thiện
- `early_stop_patience` mặc định = 15 epochs

---

## 6. Quy tắc về đánh giá

### 6.1 Metric bắt buộc phải báo cáo
Sau mỗi lần train xong, bắt buộc tính và lưu vào `outputs/results/metrics.json`:

```json
{
  "ATE_mean":  "<giá trị> m",
  "ATE_std":   "<giá trị> m",
  "MAE_tx":    "<giá trị> m",
  "MAE_ty":    "<giá trị> m",
  "MAE_tz":    "<giá trị> m",
  "MAE_rx":    "<giá trị> rad",
  "MAE_ry":    "<giá trị> rad",
  "MAE_rz":    "<giá trị> rad",
  "RMSE_tx":   "<giá trị> m",
  "epoch_best": "<số>",
  "val_loss_best": "<giá trị>"
}
```

### 6.2 Trajectory plot là bắt buộc
- Sau mỗi lần evaluate → lưu `trajectory_2d.png` vào `outputs/plots/`
- Plot phải có cả ground truth và prediction trên cùng một hình
- Không chỉ báo cáo số — phải có hình để kiểm tra trực quan

### 6.3 Tiêu chí để kết luận hệ thống "hoạt động được"
| Metric | Ngưỡng chấp nhận | Ngưỡng tốt |
|---|---|---|
| ATE mean | < 0.3m | < 0.1m |
| MAE rotation | < 0.2 rad | < 0.1 rad |
| Val loss | Giảm ổn định | Không oscillation lớn |

---

## 7. Quy tắc về Git và GitHub

### 7.1 Mỗi commit chỉ làm MỘT việc
```bash
# ✅ ĐÚNG — một commit, một mục đích rõ ràng
git commit -m "fix: sửa lỗi NaN trong PoseLoss khi std=0"

# ❌ SAI — nhồi nhiều việc vào một commit
git commit -m "sửa loss, thêm augmentation, update README"
```

### 7.2 Prefix commit bắt buộc
```
feat:     Tính năng mới
fix:      Sửa lỗi
data:     Thay đổi liên quan đến dataset
exp:      Thử nghiệm (có thể revert)
refactor: Cải thiện code không thay đổi chức năng
docs:     Cập nhật tài liệu
config:   Thay đổi hyperparameter hoặc config
```

### 7.3 Không push những file này lên GitHub
```
data/raw/images/          ← Ảnh gốc (quá lớn)
data/processed/images/    ← Ảnh đã xử lý (có thể tái tạo)
checkpoints/*.pth         ← Model weights (dùng Git LFS hoặc không push)
outputs/logs/             ← TensorBoard logs
__pycache__/
*.pyc
```

### 7.4 Cập nhật README.md khi thay đổi pipeline
- Nếu thêm/sửa bước nào trong pipeline → cập nhật README.md trong cùng commit

---

## 8. Quy tắc khi báo cáo kết quả cho người dùng

### 8.1 Luôn báo cáo theo cấu trúc này
```
✅ Đã làm gì
📊 Kết quả (số liệu cụ thể)
⚠️  Vấn đề phát hiện (nếu có)
💡 Đề xuất bước tiếp theo
```

### 8.2 Không báo cáo kết quả mà không có số liệu
```
# ❌ SAI
"Model đã train xong, kết quả tốt"

# ✅ ĐÚNG
"Model đã train xong sau 42 epochs (early stopping).
 ATE mean = 0.087m | MAE rotation = 0.063 rad
 Val loss cuối: 0.0234 — giảm ổn định, không có dấu hiệu overfit"
```

### 8.3 Khi gặp lỗi, báo cáo đầy đủ
```
# Báo cáo lỗi chuẩn
Lỗi: <tên lỗi>
Vị trí: <file:line>
Nguyên nhân: <giải thích ngắn gọn>
Đã thử: <những gì đã thử>
Đề xuất fix: <hướng giải quyết>
```

---

## 9. Những điều AI KHÔNG được tự ý quyết định

| Hành động | Phải làm gì thay thế |
|---|---|
| Thay đổi kiến trúc mạng | Đề xuất lý do, chờ xác nhận |
| Xóa hoặc ghi đè `data/raw/` | Không được làm trong mọi trường hợp |
| Thêm thư viện mới vào requirements | Đề xuất trước, chờ xác nhận |
| Thay đổi format poses.csv | Không được làm trong mọi trường hợp |
| Tự ý chuyển sang hướng tiếp cận khác (SLAM, stereo, ...) | Không được làm — đây là dự án Deep Learning based |
| Tự ý tăng độ phức tạp mô hình | Chỉ được làm theo lộ trình trong README mục 12 |

---

## 10. Checklist trước khi submit kết quả

Trước khi báo cáo hoàn thành bất kỳ task nào, AI phải tự kiểm tra:

- [ ] Code có docstring đầy đủ (INPUT, OUTPUT, CẦN ĐẠT)?
- [ ] Tensor shapes đã được comment?
- [ ] Không có magic number trong code?
- [ ] Hyperparameter đọc từ config, không hardcode?
- [ ] `pose_stats.json` đã được lưu nếu có train?
- [ ] `metrics.json` đã được cập nhật nếu có evaluate?
- [ ] `trajectory_2d.png` đã được lưu?
- [ ] Không có file thừa nằm ngoài thư mục quy định?
- [ ] README.md đã được cập nhật nếu pipeline thay đổi?
- [ ] Commit message theo đúng convention?

---

> **Nguyên tắc tối thượng**: Khi không chắc chắn về bất cứ điều gì —  
> **hỏi người dùng trước, đừng tự quyết định.**
