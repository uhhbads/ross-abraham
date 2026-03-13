# Corn Kernel Aflatoxin Detection

A deep learning pipeline for detecting aflatoxin contamination levels in corn kernels using **EfficientDet-Lite**, optimized for Raspberry Pi 4 deployment.

## 🎯 Project Overview

This project uses object detection to classify individual corn kernels in bulk images into three categories:

| Class | Description | Visual Indicators |
|-------|-------------|-------------------|
| **aflatoxin** | Kernels contaminated with aflatoxin | Yellow-green fluorescence, discoloration |
| **healthy** | Normal, uncontaminated kernels | Uniform golden color, intact structure |
| **non_aflatoxin_disease** | Kernels with other diseases | Mold, rot, insect damage (not aflatoxin) |

## 📁 Project Structure

```
ross_abraham/
├── configs/
│   └── config.yaml           # Model and training configuration
├── dataset/
│   ├── images/
│   │   ├── train/            # Training images
│   │   ├── val/              # Validation images
│   │   └── test/             # Test images
│   ├── labels/
│   │   ├── train/            # YOLO format labels
│   │   ├── val/
│   │   └── test/
│   └── annotations/          # COCO format (optional)
├── models/                   # Saved model weights
├── outputs/                  # Training outputs, logs
├── scripts/
│   └── prepare_dataset.py    # Dataset preparation tools
├── src/
│   ├── __init__.py
│   ├── augmentations.py              # Synthetic augmentation pipeline
│   ├── dataset.py                    # Custom dataset class
│   ├── train_efficientdet.py         # EfficientDet-Lite training
│   ├── inference_efficientdet_pc.py  # PC inference (GPU support)
│   ├── inference_efficientdet_rpi.py # Raspberry Pi inference
│   ├── export_efficientdet.py        # Export to ONNX/TFLite
│   └── utils.py                      # Helper functions
├── notebooks/
│   └── train.ipynb           # Interactive training notebook
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone repository
cd d:/CODE/Aperture/ross_abraham

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset

```bash
# Create annotation structure
python scripts/prepare_dataset.py --action setup --output dataset

# After annotating images with LabelImg/CVAT:
python scripts/prepare_dataset.py --action validate --input dataset/raw_images --labels dataset/raw_labels

# Split into train/val/test
python scripts/prepare_dataset.py --action split --input dataset/raw_images --labels dataset/raw_labels --output dataset
```

### 3. Train Model

**Option A: Using Jupyter Notebook (Recommended)**
```bash
# Open the training notebook
jupyter notebook notebooks/train.ipynb
```

**Option B: Using CLI**
```bash
# Train EfficientDet-Lite
python src/train_efficientdet.py train --config configs/config.yaml

# Resume training from checkpoint
python src/train_efficientdet.py train --resume models/last.pt
```

### 4. Export for Raspberry Pi 4

```bash
# Export to TFLite with INT8 quantization
python src/export_efficientdet.py --model models/best.pt --output exports --format tflite --quantization int8

# Export to ONNX (for PC/server)
python src/export_efficientdet.py --model models/best.pt --output exports --format onnx
```

### 5. Run Inference

**On Standard PC/Server (GPU Support)**
```bash
# Single image
python src/inference_efficientdet_pc.py --model models/best.pt --source test_image.jpg

# Directory of images
python src/inference_efficientdet_pc.py --model exports/model.onnx --source dataset/images/test/ --output results/

# Video file
python src/inference_efficientdet_pc.py --model models/best.pt --source video.mp4 --show
```

**On Raspberry Pi 4 (Optimized TFLite)**
```bash
# Single image
python src/inference_efficientdet_rpi.py --model exports/efficientdet_lite_int8.tflite --source test_image.jpg

# Live camera feed
python src/inference_efficientdet_rpi.py --model exports/efficientdet_lite_int8.tflite --source camera

# Run benchmark
python src/inference_efficientdet_rpi.py --model exports/efficientdet_lite_int8.tflite --benchmark

# Headless mode (no display)
python src/inference_efficientdet_rpi.py --model exports/efficientdet_lite_int8.tflite --source camera --no-display
```

## 🔧 Configuration

Edit `configs/config.yaml` to customize:

```yaml
# Model settings
model:
  architecture: "efficientdet-lite0"  # EfficientDet-Lite for RPi4
  input_size: 320                     # 320 for Lite0, 384 for Lite1
  conf_threshold: 0.25
  iou_threshold: 0.45

# Training settings
training:
  epochs: 100
  batch_size: 16
  learning_rate: 0.001

# Augmentation (synthetic data expansion)
augmentation:
  mosaic:
    enabled: true
    probability: 0.5
  copy_paste:
    enabled: true
    probability: 0.3
```

## 📊 Synthetic Augmentation

The pipeline includes powerful augmentation to expand limited datasets:

| Augmentation | Purpose |
|-------------|---------|
| **Mosaic** | Combines 4 images; critical for small object detection |
| **Copy-Paste** | Balances rare classes (aflatoxin) by pasting kernels |
| **MixUp** | Blends images for regularization |
| **Color Jitter** | Simulates lighting variations |
| **Rotation/Flip** | Handles kernel orientations |

## 🍓 Raspberry Pi 4 Deployment

### Recommended Setup

```bash
# On Raspberry Pi 4
pip install tflite-runtime opencv-python-headless numpy

# Or for ONNX Runtime
pip install onnxruntime numpy opencv-python-headless
```

### Expected Performance

| Model | Format | Quantization | FPS | Latency |
|-------|--------|--------------|-----|---------|
| YOLOv8n | TFLite | INT8 | 10-15 | 70-100ms |
| YOLOv8n | ONNX | INT8 | 8-12 | 80-125ms |

### Inference on RPi4

```python
from src.inference import CornKernelDetector

# Load optimized model
detector = CornKernelDetector(
    model_path="corn_aflatoxin_int8.tflite",
    input_size=416,
    num_threads=4  # Use all 4 cores
)

# Run detection
import cv2
image = cv2.imread("corn_sample.jpg")
detections = detector.detect(image)

# Get summary
summary = detector.get_summary(detections)
print(f"Aflatoxin: {summary['aflatoxin']}")
print(f"Healthy: {summary['healthy']}")
print(f"Other diseases: {summary['non_aflatoxin_disease']}")
```

## 📈 Training Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                    Training Pipeline                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Raw Images + Labels                                            │
│         ↓                                                        │
│  Data Augmentation (Mosaic, Copy-Paste, Color Jitter)           │
│         ↓                                                        │
│  YOLOv8n Training (GPU) → Focal Loss, AdamW                     │
│         ↓                                                        │
│  Best Model Selection (mAP50)                                    │
│         ↓                                                        │
│  Export: ONNX → INT8 Quantization → TFLite                      │
│         ↓                                                        │
│  Deploy to Raspberry Pi 4                                        │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## 📋 Dataset Annotation Guide

### YOLO Format
Each image needs a corresponding `.txt` file:
```
# Format: class_id x_center y_center width height (normalized 0-1)
0 0.45 0.32 0.12 0.15   # aflatoxin kernel
1 0.78 0.65 0.10 0.12   # healthy kernel
2 0.23 0.45 0.11 0.14   # diseased kernel
```

### Annotation Tools
- **LabelImg**: `pip install labelImg && labelImg`
- **CVAT**: https://cvat.org (online)
- **Roboflow**: https://roboflow.com (with augmentation)

## 🔬 Model Architecture

```
YOLOv8n (Optimized for Edge)
├── Backbone: CSPDarknet (modified)
│   └── Depthwise separable convolutions
├── Neck: PANet + SPP
├── Head: Decoupled detection head
│   ├── Classification: 3 classes
│   └── Regression: bbox coordinates
└── Loss: Focal Loss + CIoU Loss
```

## 📊 Evaluation Metrics

After training, evaluate with:
```bash
python src/train.py validate --model models/best.pt --split test
```

Metrics tracked:
- **mAP50**: Mean Average Precision @ IoU 0.5
- **mAP50-95**: Mean Average Precision @ IoU 0.5-0.95
- **Precision/Recall** per class
- **Confusion Matrix**

## 🐛 Troubleshooting

### Low accuracy on aflatoxin class
- Use Copy-Paste augmentation to balance class distribution
- Collect more aflatoxin-contaminated samples
- Adjust confidence threshold

### Slow inference on RPi4
- Use INT8 quantization
- Reduce input size to 320×320
- Enable all 4 CPU threads

### Out of memory during training
- Reduce batch size
- Disable mosaic augmentation
- Use gradient accumulation

## 📄 License

This project is for research purposes.

## 👥 Contributors

Corn Aflatoxin Detection Research Team
