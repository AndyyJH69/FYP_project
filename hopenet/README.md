# Hopenet Head Pose Estimation – Model Training

This folder contains all necessary code and model checkpoints used to fine-tune a pretrained Hopenet model for head pose estimation. The goal of the training was to enhance prediction accuracy, particularly for detecting student focus in a virtual classroom environment.

---

## 📦 Dataset Used

- **Name**: AFLW2000-3D
- **Size**: 2000 facial images
- **Source**: [Microsoft Research](https://www.microsoft.com/en-us/research/project/3d-face-alignment/)
- **Format**: Each image has associated yaw, pitch, and roll angle labels.
- **License**: Publicly available for academic use

**Note**: The dataset is **not included** in this repository due to size and license restrictions.

---

## 🧠 Pretrained Model

- **Base Model**: [Hopenet](https://github.com/natanielruiz/deep-head-pose)
- **Architecture**: ResNet-50 Backbone
- **Original Checkpoint**: `hopenet_robust_alpha1.pkl`
- **Fine-Tuned Checkpoint**: `fine_tuned_models/hopenet_aflw2000.pth`

---

## 🔧 Fine-Tuning Details

| Item                 | Value                    |
|----------------------|--------------------------|
| Loss Function        | SmoothL1Loss             |
| Optimizer            | Adam                     |
| Learning Rate        | 0.0001                   |
| Batch Size           | 32                       |
| Epochs               | 50                       |
| Input Size           | 224x224 RGB              |
| Device               | GPU (if available)       |
| Output               | Yaw, Pitch, Roll (in °)  |

---

## 🧪 Goal of Training

To improve model sensitivity for small head movements and better adapt to webcam-based real-time environments for **student focus monitoring**.



