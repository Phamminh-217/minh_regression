# 🤖 Indoor Markerless Visual Localization — Deep Learning Based

> **Mục tiêu dự án**: Xây dựng hệ thống định vị robot/camera trong môi trường indoor không có marker,  
> sử dụng Deep Learning để dự đoán 6-DOF pose (X, Y, Z, Roll, Pitch, Yaw) từ ảnh RGB.  
> Không yêu cầu realtime — xử lý trên chuỗi ảnh tuần tự, tích hợp thành trajectory toàn cục.

---

## 📋 Mục lục

1. [Kiến thức nền tảng cần nắm](#1-kiến-thức-nền-tảng-cần-nắm)
2. [Kiến trúc tổng thể hệ thống](#2-kiến-trúc-tổng-thể-hệ-thống)
3. [Cấu trúc thư mục dự án](#3-cấu-trúc-thư-mục-dự-án)
4. [Bước 1 — Thu thập & Gán nhãn dữ liệu](#4-bước-1--thu-thập--gán-nhãn-dữ-liệu)
5. [Bước 2 — Tiền xử lý ảnh](#5-bước-2--tiền-xử-lý-ảnh)
6. [Bước 3 — Xây dựng Dataset & DataLoader](#6-bước-3--xây-dựng-dataset--dataloader)
7. [Bước 4 — Thiết kế & Huấn luyện mạng](#7-bước-4--thiết-kế--huấn-luyện-mạng)
8. [Bước 5 — Đánh giá & Tích hợp Trajectory](#8-bước-5--đánh-giá--tích-hợp-trajectory)
9. [Quy trình chạy toàn bộ hệ thống](#9-quy-trình-chạy-toàn-bộ-hệ-thống)
10. [Cài đặt môi trường](#10-cài-đặt-môi-trường)
11. [Hướng dẫn đóng góp & cập nhật lên GitHub](#11-hướng-dẫn-đóng-góp--cập-nhật-lên-github)
12. [Lộ trình phát triển](#12-lộ-trình-phát-triển)

---

## 1. Kiến thức nền tảng cần nắm

> Đọc phần này trước khi xem code. Hiểu đúng khái niệm sẽ giúp bạn debug nhanh hơn nhiều.

### 1.1 — Pose là gì?

**Pose** (tư thế) của camera/robot trong không gian 3D được mô tả bởi **6 bậc tự do (6-DOF)**:

| Thành phần | Ký hiệu | Ý nghĩa |
|---|---|---|
| Translation X | `tx` | Dịch chuyển trái/phải (mét) |
| Translation Y | `ty` | Dịch chuyển lên/xuống (mét) |
| Translation Z | `tz` | Dịch chuyển tiến/lùi (mét) |
| Roll | `rx` | Lăn quanh trục X (độ/radian) |
| Pitch | `ry` | Ngả đầu quanh trục Y (độ/radian) |
| Yaw | `rz` | Quay quanh trục Z — hướng nhìn (độ/radian) |

```
Output vector của mạng = [tx, ty, tz, rx, ry, rz]  →  shape: (6,)
```

### 1.2 — Coordinate Frame là gì?

Hệ thống cần xác định rõ **frame tham chiếu gốc (world frame)**:
- Thường là vị trí và hướng của camera tại frame đầu tiên, hoặc
- Một điểm cố định trong phòng được chọn làm gốc tọa độ

Tất cả các pose về sau đều được biểu diễn **tương đối so với world frame** này.

### 1.3 — Ground Truth là gì và tại sao quan trọng?

Ground truth là **pose thực tế đúng** tại mỗi frame ảnh, dùng để:
- Làm nhãn (label) cho quá trình huấn luyện mạng
- Đánh giá sai số của mạng sau khi train

> ⚠️ **Cảnh báo quan trọng**: Chất lượng ground truth quyết định **toàn bộ** độ chính xác của hệ thống.  
> Ground truth sai → mạng học sai → kết quả sai dù code hoàn toàn đúng.

### 1.4 — CLAHE & Gamma Correction

Hai thuật toán tiền xử lý để xử lý ánh sáng không đồng đều trong indoor:

**CLAHE** (Contrast Limited Adaptive Histogram Equalization):
- Tăng cường contrast cục bộ theo từng vùng nhỏ của ảnh
- Không làm sáng toàn cục (tránh mất chi tiết vùng đã sáng)
- Tham số quan trọng: `clipLimit` (càng cao → contrast càng mạnh, dễ tạo nhiễu)

**Gamma Correction**:
- Công thức: `output = input ^ (1/gamma)`
- `gamma > 1` → ảnh tối đi (dùng khi ảnh quá chói)
- `gamma < 1` → ảnh sáng lên (dùng khi ảnh quá tối)

### 1.5 — Transfer Learning & Backbone

Thay vì train mạng từ đầu (tốn thời gian, cần nhiều data), ta dùng **Transfer Learning**:
- Lấy một mạng đã được train sẵn trên ImageNet (MobileNetV2, ResNet18)
- Bỏ lớp classification cuối
- Gắn thêm lớp regression để predict 6-DOF pose
- Chỉ cần fine-tune với dataset của mình

```
[Pretrained Backbone] → [Feature Vector 512-dim] → [FC Layer] → [6-DOF Pose]
```

---

## 2. Kiến trúc tổng thể hệ thống

```
┌─────────────────────────────────────────────────────────────────────┐
│                        INPUT: Chuỗi ảnh RGB                         │
│                    img_0001.jpg, img_0002.jpg, ...                   │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  BƯỚC 1: Thu thập & Gán nhãn                        │
│  - Chụp ảnh tuần tự trong môi trường indoor                         │
│  - Gán nhãn pose [tx, ty, tz, rx, ry, rz] cho mỗi ảnh              │
│  - Lưu vào poses.csv                                                 │
│  OUTPUT: dataset/ với ảnh + poses.csv                               │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  BƯỚC 2: Tiền xử lý ảnh                             │
│  - CLAHE: Cân bằng histogram thích nghi theo vùng                   │
│  - Gamma Correction: Xử lý sáng/tối toàn cục                        │
│  - Resize: Chuẩn hóa về 224×224                                     │
│  - Normalize: Chuẩn hóa giá trị pixel [0,1] hoặc ImageNet mean/std  │
│  OUTPUT: Ảnh đã xử lý (in-memory hoặc lưu ra processed/)            │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│              BƯỚC 3: Dataset & DataLoader (PyTorch)                  │
│  - PoseDataset class: đọc ảnh + pose từ CSV                         │
│  - Chia train/val/test (70/15/15)                                    │
│  - DataLoader: batch, shuffle, augmentation                          │
│  OUTPUT: DataLoader objects sẵn sàng đưa vào mạng                   │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│              BƯỚC 4: Mạng Neural (PoseNet-style)                     │
│  - Backbone: MobileNetV2 pretrained                                  │
│  - Head: Linear(1280 → 256 → 6)                                      │
│  - Loss: MSELoss trên translation + rotation riêng biệt              │
│  - Optimizer: Adam, lr=1e-4                                          │
│  OUTPUT: Model đã train (.pth), training curves                      │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│              BƯỚC 5: Đánh giá & Tích hợp Trajectory                 │
│  - Inference trên test set                                           │
│  - Tính MAE, RMSE cho translation và rotation                        │
│  - Ghép chuỗi pose → trajectory toàn cục                            │
│  - Visualize trajectory 2D/3D                                        │
│  OUTPUT: Trajectory plot, evaluation metrics                         │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 3. Cấu trúc thư mục dự án

```
indoor-visual-localization/
│
├── README.md                        ← File này
├── requirements.txt                 ← Danh sách thư viện cần cài
├── .gitignore                       ← Bỏ qua dataset lớn, model weights
│
├── data/
│   ├── raw/                         ← Ảnh gốc chưa xử lý
│   │   ├── images/
│   │   │   ├── img_0001.jpg
│   │   │   ├── img_0002.jpg
│   │   │   └── ...
│   │   └── poses.csv                ← Ground truth poses
│   │
│   └── processed/                   ← Ảnh sau tiền xử lý (optional lưu ra disk)
│       └── images/
│
├── src/
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── lighting.py              ← CLAHE, Gamma Correction
│   │   └── transforms.py            ← Resize, Normalize, Augmentation
│   │
│   ├── dataset/
│   │   ├── __init__.py
│   │   └── pose_dataset.py          ← PoseDataset class (PyTorch Dataset)
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── pose_net.py              ← Kiến trúc mạng PoseNet
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py               ← Training loop
│   │   └── losses.py                ← Custom loss functions
│   │
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py               ← MAE, RMSE, ATE
│       └── visualize.py             ← Vẽ trajectory
│
├── scripts/
│   ├── collect_data.py              ← Script hỗ trợ gán nhãn thủ công
│   ├── preprocess.py                ← Chạy tiền xử lý toàn bộ dataset
│   ├── train.py                     ← Script huấn luyện chính
│   └── evaluate.py                  ← Script đánh giá & visualize
│
├── configs/
│   └── default.yaml                 ← Tất cả hyperparameters tập trung tại đây
│
├── checkpoints/                     ← Model weights lưu tại đây (add vào .gitignore)
│   ├── best_model.pth
│   └── last_model.pth
│
├── outputs/
│   ├── logs/                        ← Training logs (TensorBoard)
│   ├── plots/                       ← Trajectory plots, loss curves
│   └── results/                     ← Evaluation metrics (JSON/CSV)
│
└── notebooks/
    ├── 01_data_exploration.ipynb    ← Khám phá dataset
    ├── 02_preprocessing_demo.ipynb  ← Demo tiền xử lý
    └── 03_model_analysis.ipynb      ← Phân tích kết quả
```

---

## 4. Bước 1 — Thu thập & Gán nhãn dữ liệu

### Mục tiêu của bước này
Tạo ra dataset gồm **ảnh + pose tương ứng** làm nguyên liệu cho toàn bộ hệ thống.

### Đầu vào
- Camera/robot di chuyển trong môi trường indoor
- Thiết bị đo ground truth (xem bên dưới)

### Đầu ra
```
data/raw/
├── images/
│   ├── img_0001.jpg   ← Frame 1
│   ├── img_0002.jpg   ← Frame 2
│   └── ...
└── poses.csv          ← Ground truth
```

### Format file `poses.csv`
```csv
filename,tx,ty,tz,rx,ry,rz
img_0001.jpg,0.000,0.000,0.000,0.000,0.000,0.000
img_0002.jpg,0.052,0.001,0.103,0.002,-0.015,0.031
img_0003.jpg,0.105,0.002,0.207,0.003,-0.028,0.063
...
```
> `tx, ty, tz` đơn vị: **mét** | `rx, ry, rz` đơn vị: **radian**

### Các phương pháp thu ground truth

| Phương pháp | Độ chính xác | Chi phí | Phù hợp khi |
|---|---|---|---|
| **Odometry + IMU** | Trung bình | Thấp | Robot có encoder + IMU sẵn |
| **Gán nhãn thủ công** | Thấp | Cao (tốn thời gian) | Dataset nhỏ, prototype |
| **OptiTrack / Vicon** | Rất cao | Rất cao | Lab có hệ thống motion capture |
| **SLAM làm GT** | Cao | Trung bình | Dùng SLAM song song để lấy trajectory |

> 💡 **Khuyến nghị**: Dùng một SLAM đã có sẵn (ORB-SLAM3, RTAB-Map) để tạo ground truth  
> trong giai đoạn đầu. Đây là cách thực tế và tiết kiệm nhất.

### Code cấu trúc — `scripts/collect_data.py`

```python
"""
Thu thập và xác nhận tính hợp lệ của dataset.
Chạy: python scripts/collect_data.py --data_dir data/raw
"""

import os
import pandas as pd
import cv2
from pathlib import Path

def validate_dataset(data_dir: str) -> dict:
    """
    Kiểm tra dataset có hợp lệ không.
    
    INPUT : data_dir — đường dẫn tới data/raw/
    OUTPUT: dict chứa thống kê dataset
    
    CẦN ĐẠT:
    - Mỗi ảnh trong poses.csv phải tồn tại trên disk
    - Không có giá trị NaN trong poses.csv
    - Số lượng ảnh >= 500 để train được (khuyến nghị >= 2000)
    """
    poses_path = Path(data_dir) / "poses.csv"
    images_dir = Path(data_dir) / "images"
    
    df = pd.read_csv(poses_path)
    
    # Kiểm tra file ảnh tồn tại
    missing = []
    for fname in df['filename']:
        if not (images_dir / fname).exists():
            missing.append(fname)
    
    stats = {
        "total_frames"  : len(df),
        "missing_images": len(missing),
        "nan_count"     : df.isnull().sum().sum(),
        "pose_range"    : {
            "tx": [df['tx'].min(), df['tx'].max()],
            "ty": [df['ty'].min(), df['ty'].max()],
            "tz": [df['tz'].min(), df['tz'].max()],
        }
    }
    
    return stats


def split_dataset(poses_csv: str, 
                  train_ratio: float = 0.70,
                  val_ratio:   float = 0.15) -> None:
    """
    Chia dataset thành train/val/test theo tỷ lệ thời gian.
    KHÔNG shuffle ngẫu nhiên vì đây là chuỗi thời gian liên tục.
    
    INPUT : poses.csv gốc
    OUTPUT: train.csv, val.csv, test.csv trong cùng thư mục
    
    CẦN ĐẠT: Tỷ lệ train/val/test = 70/15/15
    """
    df = pd.read_csv(poses_csv)
    n  = len(df)
    
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)
    
    train_df = df.iloc[:n_train]
    val_df   = df.iloc[n_train : n_train + n_val]
    test_df  = df.iloc[n_train + n_val:]
    
    base = Path(poses_csv).parent
    train_df.to_csv(base / "train.csv", index=False)
    val_df.to_csv  (base / "val.csv",   index=False)
    test_df.to_csv (base / "test.csv",  index=False)
    
    print(f"Split: {len(train_df)} train / {len(val_df)} val / {len(test_df)} test")
```

---

## 5. Bước 2 — Tiền xử lý ảnh

### Mục tiêu của bước này
Chuẩn hóa chất lượng ảnh để mạng học được các đặc trưng hình học, không bị phân tâm bởi thay đổi ánh sáng.

### Đầu vào
- Ảnh RGB gốc từ `data/raw/images/` — có thể tối, sáng không đều, nhiễu

### Đầu ra
- Ảnh đã chuẩn hóa, shape: `(224, 224, 3)`, dtype: `float32`, range: `[0, 1]`

### Thứ tự xử lý (quan trọng — không đảo thứ tự)

```
ảnh gốc BGR
    │
    ▼
[1] Chuyển sang LAB color space       ← CLAHE chỉ áp dụng trên kênh L (luminance)
    │
    ▼
[2] CLAHE trên kênh L                 ← Tăng cường contrast cục bộ
    │
    ▼
[3] Gamma Correction (nếu cần)        ← Xử lý sáng/tối toàn cục
    │
    ▼
[4] Chuyển sang RGB
    │
    ▼
[5] Resize về 224×224
    │
    ▼
[6] Normalize (ImageNet mean/std)     ← Bắt buộc khi dùng pretrained backbone
    │
    ▼
Tensor (3, 224, 224)
```

### Code cấu trúc — `src/preprocessing/lighting.py`

```python
"""
Xử lý ánh sáng cho ảnh indoor không kiểm soát.
"""

import cv2
import numpy as np
from typing import Optional


def apply_clahe(image_bgr: np.ndarray,
                clip_limit: float = 2.0,
                tile_size: int = 8) -> np.ndarray:
    """
    Áp dụng CLAHE để cân bằng histogram thích nghi.
    
    INPUT :
        image_bgr  — ảnh BGR, shape (H, W, 3), dtype uint8
        clip_limit — ngưỡng giới hạn khuếch đại (2.0 là mặc định an toàn)
                     tăng lên nếu ảnh quá tối, giảm xuống nếu tạo nhiễu
        tile_size  — kích thước vùng nhỏ để tính histogram (8x8 pixels)
    
    OUTPUT: ảnh BGR đã xử lý, shape (H, W, 3), dtype uint8
    
    CẦN ĐẠT:
        - Các vùng tối được làm sáng lên
        - Các vùng sáng không bị overexpose thêm
        - Không tạo artifact (viền sáng giả) ở biên các tile
    """
    # Chuyển sang LAB — kênh L là luminance (độ sáng)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    
    # Áp dụng CLAHE chỉ trên kênh L
    clahe = cv2.createCLAHE(clipLimit=clip_limit,
                             tileGridSize=(tile_size, tile_size))
    l_enhanced = clahe.apply(l_channel)
    
    # Ghép lại và chuyển về BGR
    lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)


def apply_gamma_correction(image_bgr: np.ndarray,
                            gamma: float = 1.0) -> np.ndarray:
    """
    Áp dụng Gamma Correction để điều chỉnh độ sáng toàn cục.
    
    INPUT :
        image_bgr — ảnh BGR, dtype uint8
        gamma     — hệ số gamma
                    > 1.0 : ảnh tối đi  (dùng khi ảnh chói)
                    < 1.0 : ảnh sáng lên (dùng khi ảnh tối)
                    = 1.0 : không thay đổi
    
    OUTPUT: ảnh BGR đã hiệu chỉnh gamma
    
    CẦN ĐẠT: Ảnh không bị clip (bão hòa) ở vùng quá sáng/tối
    """
    if gamma == 1.0:
        return image_bgr.copy()
    
    # Xây dựng lookup table cho hiệu suất (nhanh hơn áp dụng trực tiếp)
    inv_gamma = 1.0 / gamma
    table = np.array([
        ((i / 255.0) ** inv_gamma) * 255
        for i in range(256)
    ]).astype(np.uint8)
    
    return cv2.LUT(image_bgr, table)


def preprocess_image(image_bgr: np.ndarray,
                     use_clahe: bool = True,
                     clahe_clip: float = 2.0,
                     gamma: float = 1.0) -> np.ndarray:
    """
    Pipeline tiền xử lý hoàn chỉnh cho một ảnh.
    
    INPUT : ảnh BGR gốc
    OUTPUT: ảnh BGR đã xử lý
    """
    img = image_bgr.copy()
    
    if use_clahe:
        img = apply_clahe(img, clip_limit=clahe_clip)
    
    if gamma != 1.0:
        img = apply_gamma_correction(img, gamma=gamma)
    
    return img
```

### Code cấu trúc — `src/preprocessing/transforms.py`

```python
"""
PyTorch transforms cho training và inference.
"""

import torch
import torchvision.transforms as T
from torchvision.transforms import functional as F
import numpy as np
import cv2


# ImageNet normalization — bắt buộc khi dùng pretrained backbone
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
INPUT_SIZE    = 224


def get_train_transforms() -> T.Compose:
    """
    Transforms cho tập train — bao gồm augmentation nhẹ.
    
    OUTPUT: T.Compose object nhận PIL Image, trả về Tensor (3, 224, 224)
    
    CẦN ĐẠT:
        - Augmentation KHÔNG làm thay đổi pose (không flip, không rotate)
        - Chỉ augment màu sắc/brightness vì pose không phụ thuộc màu sắc
    """
    return T.Compose([
        T.Resize((INPUT_SIZE, INPUT_SIZE)),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),  # Augment ánh sáng
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms() -> T.Compose:
    """
    Transforms cho val/test — KHÔNG có augmentation.
    
    OUTPUT: T.Compose object nhận PIL Image, trả về Tensor (3, 224, 224)
    """
    return T.Compose([
        T.Resize((INPUT_SIZE, INPUT_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
```

---

## 6. Bước 3 — Xây dựng Dataset & DataLoader

### Mục tiêu của bước này
Tạo interface chuẩn PyTorch để đọc dữ liệu hiệu quả trong quá trình training.

### Đầu vào
- `data/raw/images/` — thư mục chứa ảnh
- `data/raw/train.csv`, `val.csv`, `test.csv` — poses đã chia

### Đầu ra
- `DataLoader` objects trả về batch `(images, poses)` mỗi iteration
- `images` shape: `(B, 3, 224, 224)` | `poses` shape: `(B, 6)`

### Code cấu trúc — `src/dataset/pose_dataset.py`

```python
"""
PyTorch Dataset cho bài toán Pose Estimation.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import cv2
from PIL import Image
from pathlib import Path
from typing import Tuple

from src.preprocessing.lighting import preprocess_image
from src.preprocessing.transforms import get_train_transforms, get_val_transforms


class PoseDataset(Dataset):
    """
    Dataset đọc cặp (ảnh, pose) từ thư mục ảnh và file CSV.
    
    INPUT:
        images_dir  — đường dẫn tới thư mục chứa ảnh
        poses_csv   — đường dẫn tới file CSV chứa ground truth
        split       — 'train', 'val', hoặc 'test'
        pose_stats  — dict chứa mean và std của poses để normalize
                      (None = tự tính từ data, chỉ dùng với split='train')
    
    OUTPUT của __getitem__:
        image       — Tensor (3, 224, 224), float32
        pose        — Tensor (6,), float32  [tx, ty, tz, rx, ry, rz]
    
    CẦN ĐẠT:
        - Poses phải được normalize trước khi đưa vào mạng
        - Train và val/test PHẢI dùng cùng mean/std để normalize
        - Không có memory leak khi load ảnh liên tục
    """
    
    POSE_COLUMNS = ['tx', 'ty', 'tz', 'rx', 'ry', 'rz']
    
    def __init__(self,
                 images_dir: str,
                 poses_csv:  str,
                 split:      str = 'train',
                 pose_stats: dict = None,
                 use_clahe:  bool = True,
                 clahe_clip: float = 2.0):
        
        self.images_dir = Path(images_dir)
        self.split      = split
        self.use_clahe  = use_clahe
        self.clahe_clip = clahe_clip
        
        # Đọc CSV
        self.df = pd.read_csv(poses_csv)
        
        # Transforms
        self.transform = (get_train_transforms() if split == 'train'
                          else get_val_transforms())
        
        # Normalize poses
        poses_array = self.df[self.POSE_COLUMNS].values.astype(np.float32)
        
        if pose_stats is None:
            # Chỉ tính từ training set
            self.pose_mean = poses_array.mean(axis=0)
            self.pose_std  = poses_array.std(axis=0) + 1e-8  # tránh chia 0
        else:
            self.pose_mean = pose_stats['mean']
            self.pose_std  = pose_stats['std']
        
        self.poses_normalized = (poses_array - self.pose_mean) / self.pose_std
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Đọc ảnh
        img_path = self.images_dir / self.df.iloc[idx]['filename']
        img_bgr  = cv2.imread(str(img_path))
        
        if img_bgr is None:
            raise FileNotFoundError(f"Không tìm thấy ảnh: {img_path}")
        
        # Tiền xử lý ánh sáng
        img_bgr = preprocess_image(img_bgr,
                                   use_clahe=self.use_clahe,
                                   clahe_clip=self.clahe_clip)
        
        # Chuyển BGR → RGB → PIL để dùng với torchvision transforms
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        
        # Áp dụng transforms
        image_tensor = self.transform(img_pil)
        
        # Lấy pose đã normalize
        pose_tensor = torch.tensor(self.poses_normalized[idx], dtype=torch.float32)
        
        return image_tensor, pose_tensor
    
    def get_pose_stats(self) -> dict:
        """Trả về mean/std để val/test dataset dùng cùng normalization."""
        return {'mean': self.pose_mean, 'std': self.pose_std}


def create_dataloaders(data_dir:   str,
                       batch_size: int = 32,
                       num_workers: int = 4) -> dict:
    """
    Tạo DataLoader cho train/val/test.
    
    INPUT : data_dir — đường dẫn tới data/raw/
    OUTPUT: dict với keys 'train', 'val', 'test'
    
    CẦN ĐẠT:
        - Train DataLoader có shuffle=True
        - Val/Test DataLoader có shuffle=False
        - Tất cả dùng cùng pose_stats từ training set
    """
    data_dir   = Path(data_dir)
    images_dir = data_dir / "images"
    
    # Tạo train dataset trước để lấy pose_stats
    train_dataset = PoseDataset(images_dir, data_dir / "train.csv", split='train')
    pose_stats    = train_dataset.get_pose_stats()
    
    val_dataset   = PoseDataset(images_dir, data_dir / "val.csv",
                                split='val', pose_stats=pose_stats)
    test_dataset  = PoseDataset(images_dir, data_dir / "test.csv",
                                split='test', pose_stats=pose_stats)
    
    loaders = {
        'train': DataLoader(train_dataset, batch_size=batch_size,
                            shuffle=True,  num_workers=num_workers,
                            pin_memory=True),
        'val':   DataLoader(val_dataset,   batch_size=batch_size,
                            shuffle=False, num_workers=num_workers,
                            pin_memory=True),
        'test':  DataLoader(test_dataset,  batch_size=batch_size,
                            shuffle=False, num_workers=num_workers,
                            pin_memory=True),
    }
    
    print(f"Dataset: {len(train_dataset)} train | {len(val_dataset)} val | {len(test_dataset)} test")
    return loaders, pose_stats
```

---

## 7. Bước 4 — Thiết kế & Huấn luyện mạng

### Mục tiêu của bước này
Train mạng neural học mapping từ ảnh → pose 6-DOF.

### Đầu vào
- DataLoader từ Bước 3
- Hyperparameters từ `configs/default.yaml`

### Đầu ra
- `checkpoints/best_model.pth` — model tốt nhất theo val loss
- `outputs/logs/` — TensorBoard logs
- `outputs/plots/loss_curve.png`

### CẦN ĐẠT ở bước này
- Val loss giảm liên tục, không overfit
- Translation error (MAE) < 0.1m trên val set
- Rotation error (MAE) < 5° trên val set

### Code cấu trúc — `src/models/pose_net.py`

```python
"""
Kiến trúc mạng PoseNet đơn giản dùng MobileNetV2 backbone.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights


class PoseNet(nn.Module):
    """
    Mạng predict 6-DOF pose từ ảnh RGB.
    
    Kiến trúc:
        MobileNetV2 (pretrained, frozen 70% lớp đầu)
            ↓ feature vector (1280,)
        Dropout(0.5)
        Linear(1280, 256)
        ReLU
        Linear(256, 6)
    
    INPUT : Tensor (B, 3, 224, 224)
    OUTPUT: Tensor (B, 6)  →  [tx, ty, tz, rx, ry, rz] đã normalize
    
    CẦN ĐẠT:
        - Output là pose đã normalize (không phải giá trị thực)
        - Denormalize bằng pose_stats khi inference
    """
    
    def __init__(self, dropout_rate: float = 0.5):
        super().__init__()
        
        # Load pretrained backbone
        backbone = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        
        # Lấy phần feature extractor, bỏ classifier
        self.features = backbone.features
        self.avgpool  = nn.AdaptiveAvgPool2d((1, 1))
        
        # Freeze 70% lớp đầu của backbone
        total_layers  = len(list(self.features.parameters()))
        freeze_layers = int(total_layers * 0.7)
        for i, param in enumerate(self.features.parameters()):
            if i < freeze_layers:
                param.requires_grad = False
        
        # Regression head
        self.pose_head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(1280, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 6),       # 6-DOF output
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        INPUT : x — (B, 3, 224, 224)
        OUTPUT: pose — (B, 6)
        """
        features = self.features(x)           # (B, 1280, 7, 7)
        features = self.avgpool(features)      # (B, 1280, 1, 1)
        features = torch.flatten(features, 1) # (B, 1280)
        pose     = self.pose_head(features)    # (B, 6)
        return pose
```

### Code cấu trúc — `src/training/losses.py`

```python
"""
Loss function cho pose estimation.
Translation và Rotation được tính riêng để có thể cân bằng scale.
"""

import torch
import torch.nn as nn


class PoseLoss(nn.Module):
    """
    Loss = beta * L_translation + L_rotation
    
    Lý do tách riêng:
        - Translation (mét) và Rotation (radian) có scale khác nhau
        - beta dùng để cân bằng đóng góp của hai thành phần
    
    INPUT:
        pred   — Tensor (B, 6)  [tx_n, ty_n, tz_n, rx_n, ry_n, rz_n] normalized
        target — Tensor (B, 6)  tương tự
    
    OUTPUT: scalar loss value
    """
    
    def __init__(self, beta: float = 500.0):
        """
        beta = 500 là giá trị thường dùng trong PoseNet paper.
        Điều chỉnh beta nếu:
            - Rotation loss quá nhỏ so với translation: tăng beta
            - Translation loss quá nhỏ so với rotation: giảm beta
        """
        super().__init__()
        self.beta = beta
        self.mse  = nn.MSELoss()
    
    def forward(self, pred: torch.Tensor,
                      target: torch.Tensor) -> torch.Tensor:
        
        loss_trans = self.mse(pred[:, :3], target[:, :3])   # tx, ty, tz
        loss_rot   = self.mse(pred[:, 3:], target[:, 3:])   # rx, ry, rz
        
        total_loss = self.beta * loss_trans + loss_rot
        
        return total_loss, loss_trans, loss_rot
```

### Code cấu trúc — `src/training/trainer.py`

```python
"""
Training loop với early stopping và checkpoint.
"""

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import json
import time


class Trainer:
    """
    Quản lý toàn bộ quá trình training.
    
    CẦN ĐẠT sau training:
        - best_model.pth được lưu khi val_loss thấp nhất
        - Không có overfit (val_loss không tăng liên tục)
        - Training curves mượt, không oscillation lớn
    """
    
    def __init__(self, model, loaders, pose_loss, config: dict,
                 checkpoint_dir: str = "checkpoints",
                 log_dir:        str = "outputs/logs"):
        
        self.model      = model
        self.loaders    = loaders
        self.criterion  = pose_loss
        self.config     = config
        self.device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.writer = SummaryWriter(log_dir)
        self.model.to(self.device)
        
        self.optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.get("lr", 1e-4),
            weight_decay=config.get("weight_decay", 1e-4)
        )
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=5, factor=0.5, verbose=True
        )
        
        self.best_val_loss = float('inf')
        self.patience_counter = 0
    
    def train_one_epoch(self, epoch: int) -> dict:
        self.model.train()
        total_loss = trans_loss = rot_loss = 0.0
        
        for batch_idx, (images, poses) in enumerate(self.loaders['train']):
            images = images.to(self.device)
            poses  = poses.to(self.device)
            
            self.optimizer.zero_grad()
            pred = self.model(images)
            
            loss, l_trans, l_rot = self.criterion(pred, poses)
            loss.backward()
            
            # Gradient clipping — tránh exploding gradient
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            trans_loss += l_trans.item()
            rot_loss   += l_rot.item()
        
        n = len(self.loaders['train'])
        return {
            'total': total_loss / n,
            'trans': trans_loss / n,
            'rot':   rot_loss   / n,
        }
    
    def validate(self) -> dict:
        self.model.eval()
        total_loss = trans_loss = rot_loss = 0.0
        
        with torch.no_grad():
            for images, poses in self.loaders['val']:
                images = images.to(self.device)
                poses  = poses.to(self.device)
                
                pred = self.model(images)
                loss, l_trans, l_rot = self.criterion(pred, poses)
                
                total_loss += loss.item()
                trans_loss += l_trans.item()
                rot_loss   += l_rot.item()
        
        n = len(self.loaders['val'])
        return {
            'total': total_loss / n,
            'trans': trans_loss / n,
            'rot':   rot_loss   / n,
        }
    
    def fit(self, num_epochs: int, early_stop_patience: int = 15) -> None:
        print(f"Training trên: {self.device}")
        
        for epoch in range(1, num_epochs + 1):
            t0 = time.time()
            
            train_metrics = self.train_one_epoch(epoch)
            val_metrics   = self.validate()
            
            self.scheduler.step(val_metrics['total'])
            
            # Log TensorBoard
            self.writer.add_scalar("Loss/train", train_metrics['total'], epoch)
            self.writer.add_scalar("Loss/val",   val_metrics['total'],   epoch)
            
            elapsed = time.time() - t0
            print(f"Epoch [{epoch:3d}/{num_epochs}] "
                  f"Train: {train_metrics['total']:.4f} | "
                  f"Val: {val_metrics['total']:.4f} | "
                  f"Time: {elapsed:.1f}s")
            
            # Checkpoint
            if val_metrics['total'] < self.best_val_loss:
                self.best_val_loss    = val_metrics['total']
                self.patience_counter = 0
                torch.save({
                    'epoch':      epoch,
                    'model_state_dict': self.model.state_dict(),
                    'val_loss':   self.best_val_loss,
                }, self.checkpoint_dir / "best_model.pth")
                print(f"  ✓ Saved best model (val_loss={self.best_val_loss:.4f})")
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= early_stop_patience:
                print(f"Early stopping sau {epoch} epochs.")
                break
        
        self.writer.close()
```

---

## 8. Bước 5 — Đánh giá & Tích hợp Trajectory

### Mục tiêu của bước này
Đánh giá định lượng độ chính xác và ghép các pose thành trajectory toàn cục.

### Đầu vào
- `checkpoints/best_model.pth`
- Test DataLoader + `pose_stats` từ Bước 3

### Đầu ra
- `outputs/results/metrics.json` — MAE, RMSE theo từng trục
- `outputs/plots/trajectory.png` — So sánh trajectory dự đoán vs ground truth

### Code cấu trúc — `src/evaluation/metrics.py`

```python
"""
Tính các metric đánh giá chất lượng localization.
"""

import numpy as np
import torch
from typing import Tuple


def compute_pose_errors(pred_poses:   np.ndarray,
                        gt_poses:     np.ndarray) -> dict:
    """
    Tính MAE và RMSE cho từng thành phần pose.
    
    INPUT:
        pred_poses — (N, 6) — poses dự đoán, đã denormalize (đơn vị thực)
        gt_poses   — (N, 6) — ground truth poses
    
    OUTPUT: dict chứa các metric
    
    CẦN ĐẠT:
        - Translation MAE < 0.1m   (10cm)
        - Rotation MAE  < 0.1 rad  (~5.7°)
    """
    errors = pred_poses - gt_poses
    
    labels = ['tx', 'ty', 'tz', 'rx', 'ry', 'rz']
    metrics = {}
    
    for i, label in enumerate(labels):
        metrics[f'MAE_{label}']  = float(np.mean(np.abs(errors[:, i])))
        metrics[f'RMSE_{label}'] = float(np.sqrt(np.mean(errors[:, i] ** 2)))
    
    # ATE — Absolute Trajectory Error (chỉ translation)
    trans_errors = np.linalg.norm(errors[:, :3], axis=1)
    metrics['ATE_mean'] = float(np.mean(trans_errors))
    metrics['ATE_std']  = float(np.std(trans_errors))
    metrics['ATE_max']  = float(np.max(trans_errors))
    
    return metrics


def inference_on_dataset(model, dataloader, pose_stats: dict,
                         device: str = 'cpu') -> Tuple[np.ndarray, np.ndarray]:
    """
    Chạy inference trên toàn bộ dataset, denormalize kết quả.
    
    OUTPUT:
        pred_poses — (N, 6) numpy array, đơn vị thực (mét, radian)
        gt_poses   — (N, 6) numpy array, đơn vị thực
    """
    model.eval()
    all_pred = []
    all_gt   = []
    
    mean = torch.tensor(pose_stats['mean'], device=device)
    std  = torch.tensor(pose_stats['std'],  device=device)
    
    with torch.no_grad():
        for images, poses_norm in dataloader:
            images     = images.to(device)
            poses_norm = poses_norm.to(device)
            
            pred_norm = model(images)
            
            # Denormalize: pose_real = pose_normalized * std + mean
            pred_real = pred_norm * std + mean
            gt_real   = poses_norm * std + mean
            
            all_pred.append(pred_real.cpu().numpy())
            all_gt.append(gt_real.cpu().numpy())
    
    return np.vstack(all_pred), np.vstack(all_gt)
```

### Code cấu trúc — `src/evaluation/visualize.py`

```python
"""
Visualize trajectory để kiểm tra trực quan chất lượng localization.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def plot_trajectory_2d(pred_poses: np.ndarray,
                       gt_poses:   np.ndarray,
                       save_path:  str = "outputs/plots/trajectory_2d.png") -> None:
    """
    Vẽ trajectory nhìn từ trên xuống (top-down view, X-Z plane).
    
    INPUT:
        pred_poses — (N, 6) — tx, ty, tz, rx, ry, rz
        gt_poses   — (N, 6)
    
    CẦN ĐẠT:
        - Hai trajectory phải tương đồng về hình dạng tổng thể
        - Điểm bắt đầu (★) của cả hai phải trùng hoặc rất gần nhau
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Top-down view (X-Z)
    ax = axes[0]
    ax.plot(gt_poses[:, 0],   gt_poses[:, 2],   'b-', lw=2,  label='Ground Truth', alpha=0.8)
    ax.plot(pred_poses[:, 0], pred_poses[:, 2], 'r--', lw=1.5, label='Predicted',   alpha=0.8)
    ax.scatter(*gt_poses[0, [0, 2]],   s=100, c='blue', marker='*', zorder=5, label='Start GT')
    ax.scatter(*pred_poses[0, [0, 2]], s=100, c='red',  marker='*', zorder=5, label='Start Pred')
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_title("Trajectory — Top-Down View (X-Z)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # Error per frame
    ax2 = axes[1]
    trans_errors = np.linalg.norm(pred_poses[:, :3] - gt_poses[:, :3], axis=1)
    ax2.plot(trans_errors, 'g-', lw=1.5)
    ax2.axhline(y=trans_errors.mean(), color='r', linestyle='--',
                label=f'Mean ATE: {trans_errors.mean():.3f}m')
    ax2.set_xlabel("Frame index")
    ax2.set_ylabel("Translation Error (m)")
    ax2.set_title("Absolute Translation Error per Frame")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Đã lưu trajectory plot: {save_path}")
    plt.close()
```

---

## 9. Quy trình chạy toàn bộ hệ thống

### Bước 0 — Cài đặt môi trường
```bash
git clone https://github.com/<your-username>/indoor-visual-localization.git
cd indoor-visual-localization
pip install -r requirements.txt
```

### Bước 1 — Kiểm tra dataset
```bash
python scripts/collect_data.py --data_dir data/raw --action validate
python scripts/collect_data.py --data_dir data/raw --action split
```

### Bước 2 — Tiền xử lý (optional, có thể để DataLoader xử lý on-the-fly)
```bash
python scripts/preprocess.py --input data/raw/images --output data/processed/images
```

### Bước 3 — Huấn luyện
```bash
python scripts/train.py --config configs/default.yaml
```

### Bước 4 — Theo dõi training
```bash
tensorboard --logdir outputs/logs
```

### Bước 5 — Đánh giá
```bash
python scripts/evaluate.py --checkpoint checkpoints/best_model.pth
```

---

## 10. Cài đặt môi trường

### `requirements.txt`
```
torch>=2.0.0
torchvision>=0.15.0
opencv-python>=4.8.0
numpy>=1.24.0
pandas>=2.0.0
Pillow>=10.0.0
matplotlib>=3.7.0
tensorboard>=2.13.0
pyyaml>=6.0
tqdm>=4.65.0
scikit-learn>=1.3.0
```

### `configs/default.yaml`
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

# === Checkpoints ===
checkpoint_dir: "checkpoints"
log_dir:        "outputs/logs"
```

---

## 11. Hướng dẫn đóng góp & cập nhật lên GitHub

### Thiết lập ban đầu

```bash
git init
git remote add origin https://github.com/<your-username>/indoor-visual-localization.git
```

### `.gitignore` — Tệp quan trọng, PHẢI có
```gitignore
# Dataset lớn — không push lên GitHub
data/raw/images/
data/processed/

# Model weights lớn
checkpoints/*.pth

# Python cache
__pycache__/
*.pyc
*.pyo
.ipynb_checkpoints/

# Logs (optional — có thể push nếu muốn theo dõi)
outputs/logs/

# Môi trường ảo
venv/
.env/
```

### Quy trình cập nhật code lên GitHub

```bash
# 1. Kiểm tra những gì đã thay đổi
git status

# 2. Thêm file đã sửa
git add src/models/pose_net.py           # Thêm file cụ thể
git add .                                 # Hoặc thêm tất cả

# 3. Commit với message rõ ràng
git commit -m "feat: thêm dropout vào pose_head để giảm overfit"

# 4. Push lên GitHub
git push origin main
```

### Convention cho commit message

| Prefix | Ý nghĩa | Ví dụ |
|---|---|---|
| `feat:` | Tính năng mới | `feat: thêm ResNet18 backbone` |
| `fix:` | Sửa lỗi | `fix: sửa lỗi NaN trong loss` |
| `data:` | Cập nhật dataset | `data: thêm 500 ảnh phòng lab` |
| `exp:` | Thử nghiệm | `exp: thử beta=1000 cho loss` |
| `docs:` | Cập nhật tài liệu | `docs: cập nhật README bước 4` |
| `refactor:` | Cải thiện code | `refactor: tách losses.py riêng` |

### Cấu trúc branch khuyến nghị

```
main          ← Branch ổn định, chỉ merge khi đã test xong
  └── dev     ← Branch phát triển hàng ngày
        ├── feat/resnet-backbone
        ├── exp/higher-resolution
        └── fix/dataloader-memory-leak
```

---

## 12. Lộ trình phát triển

| Giai đoạn | Mục tiêu | Tiêu chí hoàn thành |
|---|---|---|
| **v0.1** | Pipeline chạy được end-to-end | Train xong, có trajectory plot |
| **v0.2** | Cải thiện preprocessing | ATE giảm ≥ 20% so với v0.1 |
| **v0.3** | Tăng chất lượng ground truth | ATE < 0.1m trên test set |
| **v0.4** | Thử ResNet34 backbone | So sánh accuracy vs inference speed |
| **v1.0** | Tích hợp temporal (LSTM) | Trajectory mượt hơn, giảm jitter |

---

> **Ghi chú cập nhật**: README này được cập nhật cùng với code.  
> Mỗi khi thay đổi kiến trúc hoặc pipeline, cập nhật phần tương ứng và commit cùng lúc.
