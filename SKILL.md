# Indoor Visual Localization

## AI Agent Skill Guide & Project README

This repository implements an **indoor markerless visual localization system** using deep learning.  
The system receives RGB images captured sequentially in an indoor environment and predicts the 6-DOF pose:

```text
Pose = [x, y, z, roll, pitch, yaw]
```

The final goal is to estimate the global trajectory of a camera or mobile robot from sequential image frames.

This README is also designed as a **machine-readable skill document for AI agents**.  
Any AI agent working on this project must read and follow this document before generating, modifying, or refactoring code.

---

# 1. System Overview

## 1.1 Main Objective

The goal of this project is to build a simple but clean deep learning-based indoor localization pipeline.

The system performs:

```text
RGB image → preprocessing → neural network → 6-DOF pose prediction → trajectory evaluation
```

This is a **markerless localization system**, meaning it does not require artificial markers such as QR codes, AprilTags, ArUco markers, or reflective landmarks.

---

## 1.2 Final Pose Output

Each image corresponds to one ground truth pose:

```text
[x, y, z, roll, pitch, yaw]
```

Default unit convention:

```text
x, y, z             → meters
roll, pitch, yaw    → radians
```

If the dataset stores angles in degrees, the conversion must be handled explicitly inside the dataset loader.

---

# 2. System Pipeline

The complete pipeline is:

```text
1. Data Collection and Labeling
   ↓
2. Image Preprocessing
   ↓
3. Pose Dataset Loading
   ↓
4. PoseNet-style Deep Learning Model
   ↓
5. Training and Validation
   ↓
6. Pose Prediction
   ↓
7. Trajectory Evaluation
   ↓
8. Visualization and Result Export
```

More specifically:

```text
Raw RGB Images
    ↓
CLAHE / Gamma Correction / Resize / Normalize
    ↓
PoseDataset
    ↓
PoseNet-style CNN
    ↓
Predicted 6-DOF Pose
    ↓
Loss Computation
    ↓
Evaluation Metrics
    ↓
Trajectory Visualization
```

---

# 3. Project Directory Structure

The project must follow this structure:

```text
indoor-visual-localization/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/
│   │   ├── images/
│   │   │   ├── img_0001.jpg
│   │   │   ├── img_0002.jpg
│   │   │   └── ...
│   │   └── poses.csv
│   │
│   └── processed/
│       └── images/
│
├── src/
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── lighting.py
│   │   └── transforms.py
│   │
│   ├── dataset/
│   │   ├── __init__.py
│   │   └── pose_dataset.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── pose_net.py
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py
│   │   └── losses.py
│   │
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py
│       └── visualize.py
│
├── scripts/
│   ├── collect_data.py
│   ├── preprocess.py
│   ├── train.py
│   └── evaluate.py
│
├── configs/
│   └── default.yaml
│
├── checkpoints/
│   ├── best_model.pth
│   └── last_model.pth
│
├── outputs/
│   ├── logs/
│   ├── plots/
│   └── results/
│
└── notebooks/
    ├── 01_data_exploration.ipynb
    ├── 02_preprocessing_demo.ipynb
    └── 03_model_analysis.ipynb
```

AI agents must not break this structure.

---

# 4. Design Philosophy for AI Agents

This project must be designed to be understandable by both humans and AI agents.

The core principle is:

```text
Clear structure → clear data flow → clear module responsibility → reliable generated code
```

AI agents should not generate isolated code snippets without understanding the full system architecture.

Every code contribution must respect:

```text
modularity
semantic naming
clear input/output
config-driven parameters
correct pose representation
reproducibility
debuggability
```

---

# 5. Module Responsibility

## 5.1 `src/preprocessing/lighting.py`

Purpose:

Handle lighting normalization for unstable indoor illumination.

Expected functions:

```python
def apply_clahe(image):
    pass

def apply_gamma_correction(image, gamma):
    pass

def normalize_lighting(image, use_clahe=True, gamma=None):
    pass
```

Responsibilities:

```text
- Apply CLAHE
- Apply Gamma Correction
- Normalize indoor lighting conditions
```

Rules:

```text
- Do not load datasets here.
- Do not define neural networks here.
- Do not resize images here unless explicitly required.
- Do not perform training here.
```

---

## 5.2 `src/preprocessing/transforms.py`

Purpose:

Define image transforms for training, validation, and testing.

Expected functions:

```python
def get_train_transforms(config):
    pass

def get_val_transforms(config):
    pass

def get_test_transforms(config):
    pass
```

Responsibilities:

```text
- Resize image
- Normalize image
- Convert image to tensor
- Apply optional augmentation
```

Default image size:

```text
224 × 224
```

Expected model input:

```text
[batch_size, 3, H, W]
```

Recommended normalization for pretrained CNN backbones:

```python
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

Rules:

```text
- Do not load CSV files here.
- Do not calculate losses here.
- Do not evaluate trajectory here.
```

---

## 5.3 `src/dataset/pose_dataset.py`

Purpose:

Define the PyTorch dataset for image-pose pairs.

Expected class:

```python
class PoseDataset(torch.utils.data.Dataset):
    def __init__(self, image_dir, pose_csv, transform=None, angle_unit="rad"):
        pass

    def __len__(self):
        pass

    def __getitem__(self, idx):
        pass
```

Expected output:

```python
image_tensor, pose_tensor
```

Expected tensor shapes:

```text
image_tensor.shape = [3, H, W]
pose_tensor.shape  = [6]
```

Responsibilities:

```text
- Read image paths
- Read pose CSV
- Match image file names with pose values
- Convert angles if needed
- Return image tensor and pose tensor
```

Rules:

```text
- Pose vector order must be [x, y, z, roll, pitch, yaw].
- Missing images must raise a clear error.
- Missing pose values must raise a clear error.
- Dataset class must not train the model.
- Dataset class must not define the model.
```

---

## 5.4 `src/models/pose_net.py`

Purpose:

Define the deep learning model for direct pose regression.

Expected class:

```python
class PoseNet(nn.Module):
    def __init__(self, backbone="resnet18", pretrained=True, output_dim=6):
        pass

    def forward(self, x):
        pass
```

Expected input:

```text
x.shape = [batch_size, 3, H, W]
```

Expected output:

```text
output.shape = [batch_size, 6]
```

Recommended backbones:

```text
resnet18
mobilenet_v2
```

Responsibilities:

```text
- Load CNN backbone
- Replace classification head with pose regression head
- Output 6-DOF pose vector
```

Rules:

```text
- Do not put training loop inside this file.
- Do not load datasets inside this file.
- Do not compute evaluation metrics inside this file.
- Output dimension must be configurable but default to 6.
```

---

## 5.5 `src/training/losses.py`

Purpose:

Define loss functions for pose regression.

Expected functions:

```python
def pose_mse_loss(pred_pose, gt_pose):
    pass

def weighted_pose_loss(pred_pose, gt_pose, translation_weight=1.0, rotation_weight=1.0):
    pass
```

The pose vector must be split into:

```python
translation = pose[:, 0:3]   # x, y, z
rotation    = pose[:, 3:6]   # roll, pitch, yaw
```

Recommended loss structure:

```python
translation_loss = mse(pred_pose[:, 0:3], gt_pose[:, 0:3])
rotation_loss    = mse(pred_pose[:, 3:6], gt_pose[:, 3:6])

total_loss = translation_weight * translation_loss + rotation_weight * rotation_loss
```

Rules:

```text
- Do not treat translation and rotation as the same physical quantity.
- Translation and rotation weights must come from config.
- Do not train or evaluate the model in this file.
```

---

## 5.6 `src/training/trainer.py`

Purpose:

Implement the training and validation loop.

Expected class:

```python
class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, config):
        pass

    def train_one_epoch(self, epoch):
        pass

    def validate(self, epoch):
        pass

    def fit(self):
        pass

    def save_checkpoint(self, path, is_best=False):
        pass
```

Responsibilities:

```text
- Run training loop
- Run validation loop
- Track training loss
- Track validation loss
- Save checkpoints
- Log results
```

Rules:

```text
- Save last model to checkpoints/last_model.pth.
- Save best model to checkpoints/best_model.pth.
- Do not hardcode paths.
- Use config for training parameters.
```

---

## 5.7 `src/evaluation/metrics.py`

Purpose:

Calculate localization and trajectory errors.

Expected functions:

```python
def mae(pred, gt):
    pass

def rmse(pred, gt):
    pass

def translation_rmse(pred, gt):
    pass

def rotation_rmse(pred, gt):
    pass

def ate(pred_positions, gt_positions):
    pass
```

Expected input:

```text
pred.shape = [N, 6]
gt.shape   = [N, 6]
```

Required metrics:

```text
- MAE for x, y, z
- RMSE for x, y, z
- MAE for roll, pitch, yaw
- RMSE for roll, pitch, yaw
- Translation RMSE
- Rotation RMSE
- ATE
```

Rules:

```text
- Translation metrics use x, y, z.
- Rotation metrics use roll, pitch, yaw.
- ATE uses the position trajectory.
- This file must return numbers, not plots.
```

---

## 5.8 `src/evaluation/visualize.py`

Purpose:

Visualize predicted and ground truth trajectories.

Expected functions:

```python
def plot_xy_trajectory(pred, gt, save_path=None):
    pass

def plot_xyz_trajectory(pred, gt, save_path=None):
    pass

def plot_pose_error(error, save_path=None):
    pass
```

Responsibilities:

```text
- Plot predicted trajectory
- Plot ground truth trajectory
- Plot pose error over time
- Save visualization figures
```

Recommended output directory:

```text
outputs/plots/
```

Rules:

```text
- Do not compute training loss here.
- Do not define the model here.
- Do not train here.
```

---

# 6. Script Responsibility

## 6.1 `scripts/collect_data.py`

Purpose:

Support image collection and manual/semi-automatic labeling.

Possible responsibilities:

```text
- Capture image sequence
- Save image frames
- Create initial pose CSV template
- Help synchronize images with ground truth pose
```

Rules:

```text
- Do not train the model.
- Do not define PoseNet here.
- Do not calculate final evaluation metrics here.
```

---

## 6.2 `scripts/preprocess.py`

Purpose:

Run preprocessing over all raw images.

Expected flow:

```text
Load config
Read raw images from data/raw/images/
Apply lighting normalization
Apply resize if needed
Save processed images to data/processed/images/
```

Rules:

```text
- Use src/preprocessing/lighting.py.
- Use src/preprocessing/transforms.py where needed.
- Do not define model architecture here.
- Do not train model here.
```

---

## 6.3 `scripts/train.py`

Purpose:

Main training entry point.

Expected flow:

```python
load config
set random seed
create transforms
create dataset
create dataloader
create model
create loss function
create optimizer
create trainer
run training
save checkpoints
```

Rules:

```text
- Use PoseDataset from src/dataset/pose_dataset.py.
- Use PoseNet from src/models/pose_net.py.
- Use loss functions from src/training/losses.py.
- Use Trainer from src/training/trainer.py.
- Do not write a large training loop directly inside train.py.
```

---

## 6.4 `scripts/evaluate.py`

Purpose:

Evaluate a trained model.

Expected flow:

```python
load config
load test/validation dataset
load checkpoint
run inference
calculate metrics
save results
plot trajectory
```

Rules:

```text
- Use metrics from src/evaluation/metrics.py.
- Use visualization functions from src/evaluation/visualize.py.
- Save metrics to outputs/results/.
- Save plots to outputs/plots/.
- Do not train the model here.
```

---

# 7. Configuration Rules

All important hyperparameters and paths must be stored in:

```text
configs/default.yaml
```

Agents must avoid hardcoding parameters.

Recommended config:

```yaml
project:
  name: indoor-visual-localization
  seed: 42

data:
  raw_image_dir: data/raw/images
  processed_image_dir: data/processed/images
  pose_csv: data/raw/poses.csv
  angle_unit: rad

image:
  input_size: [224, 224]
  use_clahe: true
  use_gamma: true
  gamma: 1.2
  normalize: true

model:
  name: posenet
  backbone: resnet18
  pretrained: true
  output_dim: 6

training:
  epochs: 50
  batch_size: 16
  learning_rate: 0.0001
  weight_decay: 0.00001
  translation_weight: 1.0
  rotation_weight: 1.0
  device: cuda

checkpoint:
  dir: checkpoints
  best_model: checkpoints/best_model.pth
  last_model: checkpoints/last_model.pth

outputs:
  logs_dir: outputs/logs
  plots_dir: outputs/plots
  results_dir: outputs/results
```

Rules:

```text
- If a parameter may change between experiments, put it in config.
- Do not hardcode paths in src/ modules.
- Scripts should load config once and pass values to modules.
```

---

# 8. Dataset Format

## 8.1 Image Folder

Expected image folder:

```text
data/raw/images/
├── img_0001.jpg
├── img_0002.jpg
├── img_0003.jpg
└── ...
```

## 8.2 Pose CSV

Expected CSV format:

```csv
image_name,x,y,z,roll,pitch,yaw
img_0001.jpg,0.00,0.00,0.00,0.00,0.00,0.00
img_0002.jpg,0.05,0.01,0.00,0.00,0.00,0.02
img_0003.jpg,0.10,0.02,0.00,0.00,0.00,0.04
```

Alternative if angles are in degrees:

```csv
image_name,x,y,z,roll_deg,pitch_deg,yaw_deg
img_0001.jpg,0.00,0.00,0.00,0.00,0.00,0.00
img_0002.jpg,0.05,0.01,0.00,0.00,0.00,1.20
```

Rules:

```text
- image_name must match actual file names.
- Pose order must not be changed.
- Missing images must raise FileNotFoundError.
- Missing pose values must raise ValueError.
- Angle unit must be specified in config.
```

---

# 9. Pose Representation Rules

The fixed pose order is:

```text
[x, y, z, roll, pitch, yaw]
```

Do not change it silently.

Recommended variable names:

```python
x = pose[0]
y = pose[1]
z = pose[2]
roll = pose[3]
pitch = pose[4]
yaw = pose[5]
```

When batching:

```python
translation = pose[:, 0:3]
rotation = pose[:, 3:6]
```

For indoor mobile robot experiments on flat ground, `z`, `roll`, and `pitch` may be nearly constant.  
However, the system should still preserve the 6-DOF format unless the user explicitly requests a 3-DOF version.

---

# 10. Deep Learning Rules

## 10.1 Model Input

The model input must be:

```text
image_tensor.shape = [batch_size, 3, H, W]
```

Default:

```text
H = 224
W = 224
```

## 10.2 Model Output

The model output must be:

```text
pred_pose.shape = [batch_size, 6]
```

Output order:

```text
[x, y, z, roll, pitch, yaw]
```

## 10.3 Backbone

Recommended first-version backbones:

```text
resnet18
mobilenet_v2
```

Do not start with overly complex networks unless the base system is already working.

## 10.4 Loss Design

Use a weighted translation-rotation loss:

```python
translation_loss = mse(pred_pose[:, 0:3], gt_pose[:, 0:3])
rotation_loss = mse(pred_pose[:, 3:6], gt_pose[:, 3:6])

total_loss = translation_weight * translation_loss + rotation_weight * rotation_loss
```

This prevents the model from mixing position and orientation as identical quantities.

---

# 11. Evaluation Rules

The system must evaluate both position and orientation.

Required metrics:

```text
MAE for x, y, z
RMSE for x, y, z
MAE for roll, pitch, yaw
RMSE for roll, pitch, yaw
Translation RMSE
Rotation RMSE
ATE
```

Recommended JSON result format:

```json
{
  "mae_x": 0.04,
  "mae_y": 0.05,
  "mae_z": 0.02,
  "rmse_x": 0.06,
  "rmse_y": 0.07,
  "rmse_z": 0.03,
  "translation_rmse": 0.12,
  "rotation_rmse": 0.05,
  "ate": 0.15
}
```

Save evaluation results to:

```text
outputs/results/evaluation_results.json
```

---

# 12. Visualization Rules

The most important visualization for indoor localization is the X-Y trajectory.

Expected plot:

```text
x-axis: X position in meters
y-axis: Y position in meters
```

The trajectory plot must compare:

```text
- Ground truth trajectory
- Predicted trajectory
```

Recommended output files:

```text
outputs/plots/xy_trajectory.png
outputs/plots/xyz_trajectory.png
outputs/plots/pose_error.png
outputs/plots/loss_curve.png
```

---

# 13. Coding Rules for AI Agents

## 13.1 Before Writing Code

Before writing code, an AI agent must identify:

```text
1. Which module should contain this code?
2. What is the expected input?
3. What is the expected output?
4. Does this code depend on config?
5. Does this code violate module responsibility?
6. Does this code preserve the pose order?
```

If the code belongs to `src/`, it should be reusable.

If the code belongs to `scripts/`, it should be an executable entry point.

---

## 13.2 Import Style

Use explicit imports.

Good:

```python
from src.dataset.pose_dataset import PoseDataset
from src.models.pose_net import PoseNet
from src.training.trainer import Trainer
from src.training.losses import weighted_pose_loss
from src.evaluation.metrics import rmse, mae
```

Avoid:

```python
from utils import *
from model import *
```

---

## 13.3 Naming Convention

Use semantic names.

Good:

```python
pred_pose
gt_pose
image_tensor
pose_tensor
translation_error
rotation_error
trajectory_rmse
```

Bad:

```python
a
b
data1
result2
final_output
```

Good file names:

```text
pose_dataset.py
pose_net.py
losses.py
metrics.py
visualize.py
```

Bad file names:

```text
test.py
new.py
final.py
model2.py
```

---

## 13.4 Error Handling

Code should fail clearly.

Examples:

```python
if not os.path.exists(image_dir):
    raise FileNotFoundError(f"Image directory not found: {image_dir}")
```

```python
if pose.shape[-1] != 6:
    raise ValueError(f"Expected pose vector with 6 values, got {pose.shape[-1]}")
```

```python
if image is None:
    raise FileNotFoundError(f"Failed to load image: {image_path}")
```

Avoid silent failures.

---

# 14. Reproducibility Rules

Training scripts should support reproducibility.

Required function:

```python
def set_random_seed(seed):
    pass
```

It should set seeds for:

```text
Python random
NumPy
PyTorch CPU
PyTorch CUDA
```

The seed value must come from:

```text
configs/default.yaml
```

---

# 15. Minimum Complete System

A minimum complete version must include:

```text
1. configs/default.yaml
2. src/dataset/pose_dataset.py
3. src/preprocessing/lighting.py
4. src/preprocessing/transforms.py
5. src/models/pose_net.py
6. src/training/losses.py
7. src/training/trainer.py
8. scripts/train.py
9. src/evaluation/metrics.py
10. src/evaluation/visualize.py
11. scripts/evaluate.py
```

The system is incomplete if it can train but cannot evaluate trajectory error.

---

# 16. Recommended Implementation Order

AI agents should implement the system in this order:

```text
1. configs/default.yaml
2. src/dataset/pose_dataset.py
3. src/preprocessing/transforms.py
4. src/preprocessing/lighting.py
5. src/models/pose_net.py
6. src/training/losses.py
7. src/training/trainer.py
8. scripts/train.py
9. src/evaluation/metrics.py
10. src/evaluation/visualize.py
11. scripts/evaluate.py
12. notebooks for analysis
```

This order reduces dependency errors.

---

# 17. Agent Workflow

When asked to write code, the AI agent must follow this workflow:

```text
Step 1: Identify target module.
Step 2: Check expected input and output.
Step 3: Write minimal clean implementation.
Step 4: Keep all parameters config-driven.
Step 5: Add useful error handling.
Step 6: Add concise comments only where necessary.
Step 7: Avoid modifying unrelated files.
Step 8: Preserve pose format and data flow.
```

Examples:

If the user asks:

```text
Write the dataset loader.
```

Modify:

```text
src/dataset/pose_dataset.py
```

Do not modify:

```text
scripts/train.py
```

If the user asks:

```text
Write the training script.
```

Modify:

```text
scripts/train.py
src/training/trainer.py
src/training/losses.py
```

If the user asks:

```text
Add RMSE and MAE.
```

Modify:

```text
src/evaluation/metrics.py
```

If the user asks:

```text
Add trajectory plot.
```

Modify:

```text
src/evaluation/visualize.py
```

---

# 18. What AI Agents Must Not Do

AI agents must not:

```text
- Put all logic into one file.
- Put training loop inside the model file.
- Put dataset loading inside the model file.
- Hardcode dataset paths.
- Change the pose vector order silently.
- Mix preprocessing, training, and evaluation in one file.
- Save model weights inside src/.
- Save large datasets into git.
- Use unclear variable names.
- Ignore configs/default.yaml.
- Ignore angle unit conversion.
- Compute metrics without separating translation and rotation.
- Modify unrelated files without a clear reason.
- Add advanced SLAM features before the base system works.
```

---

# 19. Git and Storage Rules

Large files should not be committed to git.

Recommended `.gitignore` entries:

```gitignore
data/raw/
data/processed/
checkpoints/
outputs/logs/
outputs/plots/
outputs/results/
*.pth
*.pt
*.onnx
__pycache__/
.ipynb_checkpoints/
```

The repository should track code, configs, and documentation.

It should not track:

```text
large datasets
trained model weights
temporary outputs
cache files
```

---

# 20. Recommended Requirements

Recommended `requirements.txt`:

```text
numpy
pandas
opencv-python
matplotlib
pyyaml
tqdm
torch
torchvision
tensorboard
scikit-learn
```

Optional:

```text
albumentations
plotly
open3d
```

---

# 21. First Version Scope

The first version should remain simple.

In scope:

```text
- RGB image input
- CLAHE / Gamma Correction
- Resize and Normalize
- PoseDataset
- ResNet18 or MobileNetV2 backbone
- Direct 6-DOF pose regression
- Weighted pose loss
- MAE, RMSE, ATE
- X-Y trajectory visualization
```

Out of scope for the first version:

```text
- Pose graph optimization
- Loop closure
- Visual SLAM
- Transformer sequence model
- IMU fusion
- Wheel odometry fusion
- Real-time deployment
```

These should only be added after the base system works correctly.

---

# 22. Advanced Extension Roadmap

After the base system is stable, possible extensions include:

```text
1. Temporal smoothing
2. LSTM or Transformer for sequential pose prediction
3. Visual odometry branch
4. Pose graph optimization
5. Uncertainty estimation
6. Sensor fusion with IMU
7. Sensor fusion with wheel odometry
8. Real-time inference
9. ONNX export
10. ROS2 integration
```

Agents must not add these extensions unless explicitly requested.

---

# 23. System-Level Mental Model

AI agents should understand this project as:

```text
A supervised deep pose regression system for indoor visual localization.
```

The model learns:

```text
RGB image → 6-DOF pose
```

The trajectory is obtained by predicting poses for sequential frames.

This project does not initially perform:

```text
classical feature matching
bundle adjustment
SLAM loop closure
marker detection
```

The first priority is:

```text
simple, clean, reproducible localization pipeline
```

not maximum algorithmic complexity.

---

# 24. Final Rule for AI Agents

When writing code for this repository, always optimize for:

```text
clarity
modularity
reproducibility
correct pose representation
correct data flow
easy debugging
```

A simple, clean, working localization pipeline is better than a complicated unstable system.

Before generating any code, read this README and follow the architecture.
