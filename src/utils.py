"""
Corn Kernel Aflatoxin Detection - Utility Functions
Helper functions for visualization, metrics, data conversion, and more.
"""

import os
import cv2
import json
import yaml
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from collections import defaultdict
import shutil
import random


# =============================================================================
# Dataset Utilities
# =============================================================================

def convert_coco_to_yolo(
    coco_json_path: str,
    output_dir: str,
    images_dir: str
) -> None:
    """
    Convert COCO format annotations to YOLO format.
    
    Args:
        coco_json_path: Path to COCO JSON annotation file
        output_dir: Output directory for YOLO txt files
        images_dir: Directory containing images
    """
    with open(coco_json_path, 'r') as f:
        coco = json.load(f)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Create image id to filename mapping
    img_id_to_info = {img['id']: img for img in coco['images']}
    
    # Create category id mapping (COCO uses 1-indexed, YOLO uses 0-indexed)
    cat_id_map = {cat['id']: i for i, cat in enumerate(coco['categories'])}
    
    # Group annotations by image
    annotations_by_image = defaultdict(list)
    for ann in coco['annotations']:
        annotations_by_image[ann['image_id']].append(ann)
    
    # Convert each image's annotations
    for img_id, annotations in annotations_by_image.items():
        img_info = img_id_to_info[img_id]
        img_w, img_h = img_info['width'], img_info['height']
        
        # Output filename (same as image but .txt)
        img_filename = Path(img_info['file_name']).stem
        output_path = Path(output_dir) / f"{img_filename}.txt"
        
        with open(output_path, 'w') as f:
            for ann in annotations:
                # COCO bbox: [x, y, width, height] (top-left corner)
                x, y, w, h = ann['bbox']
                
                # Convert to YOLO format: [class_id, x_center, y_center, width, height] (normalized)
                x_center = (x + w / 2) / img_w
                y_center = (y + h / 2) / img_h
                norm_w = w / img_w
                norm_h = h / img_h
                
                class_id = cat_id_map[ann['category_id']]
                
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n")
    
    print(f"Converted {len(annotations_by_image)} images to YOLO format")
    print(f"Output directory: {output_dir}")


def convert_yolo_to_coco(
    yolo_labels_dir: str,
    images_dir: str,
    output_json_path: str,
    class_names: List[str]
) -> None:
    """
    Convert YOLO format annotations to COCO format.
    
    Args:
        yolo_labels_dir: Directory containing YOLO txt files
        images_dir: Directory containing images
        output_json_path: Output path for COCO JSON file
        class_names: List of class names
    """
    coco = {
        'images': [],
        'annotations': [],
        'categories': []
    }
    
    # Add categories
    for i, name in enumerate(class_names):
        coco['categories'].append({
            'id': i,
            'name': name,
            'supercategory': 'corn_kernel'
        })
    
    ann_id = 0
    
    # Process each label file
    labels_dir = Path(yolo_labels_dir)
    images_dir = Path(images_dir)
    
    for label_path in sorted(labels_dir.glob('*.txt')):
        # Find corresponding image
        img_path = None
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            candidate = images_dir / f"{label_path.stem}{ext}"
            if candidate.exists():
                img_path = candidate
                break
        
        if img_path is None:
            continue
        
        # Get image dimensions
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        img_h, img_w = img.shape[:2]
        img_id = len(coco['images'])
        
        # Add image info
        coco['images'].append({
            'id': img_id,
            'file_name': img_path.name,
            'width': img_w,
            'height': img_h
        })
        
        # Read YOLO annotations
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                class_id = int(parts[0])
                x_center = float(parts[1]) * img_w
                y_center = float(parts[2]) * img_h
                w = float(parts[3]) * img_w
                h = float(parts[4]) * img_h
                
                # Convert to COCO format (top-left corner)
                x = x_center - w / 2
                y = y_center - h / 2
                
                coco['annotations'].append({
                    'id': ann_id,
                    'image_id': img_id,
                    'category_id': class_id,
                    'bbox': [x, y, w, h],
                    'area': w * h,
                    'iscrowd': 0
                })
                ann_id += 1
    
    # Save COCO JSON
    with open(output_json_path, 'w') as f:
        json.dump(coco, f, indent=2)
    
    print(f"Converted {len(coco['images'])} images to COCO format")
    print(f"Total annotations: {len(coco['annotations'])}")
    print(f"Output: {output_json_path}")


def split_dataset(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42
) -> Dict[str, int]:
    """
    Split dataset into train/val/test sets.
    
    Args:
        images_dir: Source images directory
        labels_dir: Source labels directory
        output_dir: Output base directory
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        test_ratio: Ratio for test set
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary with split counts
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    
    random.seed(seed)
    
    # Get all images with labels
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    output_dir = Path(output_dir)
    
    image_files = []
    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
        image_files.extend(images_dir.glob(f'*{ext}'))
        image_files.extend(images_dir.glob(f'*{ext.upper()}'))
    
    # Filter to only images with labels
    valid_images = []
    for img_path in image_files:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            valid_images.append((img_path, label_path))
    
    # Shuffle
    random.shuffle(valid_images)
    
    # Calculate split indices
    n = len(valid_images)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    splits = {
        'train': valid_images[:train_end],
        'val': valid_images[train_end:val_end],
        'test': valid_images[val_end:]
    }
    
    # Create output directories and copy files
    counts = {}
    for split_name, files in splits.items():
        img_out_dir = output_dir / 'images' / split_name
        lbl_out_dir = output_dir / 'labels' / split_name
        
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)
        
        for img_path, lbl_path in files:
            shutil.copy(img_path, img_out_dir / img_path.name)
            shutil.copy(lbl_path, lbl_out_dir / lbl_path.name)
        
        counts[split_name] = len(files)
    
    print(f"Dataset split complete:")
    print(f"  Train: {counts['train']} images")
    print(f"  Val: {counts['val']} images")
    print(f"  Test: {counts['test']} images")
    print(f"Output: {output_dir}")
    
    return counts


# =============================================================================
# Visualization Utilities
# =============================================================================

def visualize_annotations(
    image_path: str,
    labels_path: str,
    class_names: List[str],
    output_path: Optional[str] = None,
    show: bool = True
) -> np.ndarray:
    """
    Visualize image with YOLO format annotations.
    
    Args:
        image_path: Path to image
        labels_path: Path to YOLO labels file
        class_names: List of class names
        output_path: Optional path to save visualization
        show: Whether to display the image
        
    Returns:
        Annotated image
    """
    # Colors for each class
    colors = [
        (255, 0, 0),    # Red - aflatoxin
        (0, 255, 0),    # Green - healthy
        (255, 165, 0)   # Orange - non-aflatoxin disease
    ]
    
    # Load image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    
    # Load labels
    if os.path.exists(labels_path):
        with open(labels_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                class_id = int(parts[0])
                x_center = float(parts[1]) * w
                y_center = float(parts[2]) * h
                box_w = float(parts[3]) * w
                box_h = float(parts[4]) * h
                
                x1 = int(x_center - box_w / 2)
                y1 = int(y_center - box_h / 2)
                x2 = int(x_center + box_w / 2)
                y2 = int(y_center + box_h / 2)
                
                color = colors[class_id] if class_id < len(colors) else (255, 255, 255)
                
                # Draw box
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                
                # Draw label
                label = class_names[class_id] if class_id < len(class_names) else str(class_id)
                cv2.putText(image, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    if output_path:
        cv2.imwrite(output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    
    if show:
        plt.figure(figsize=(12, 8))
        plt.imshow(image)
        plt.axis('off')
        plt.title(Path(image_path).name)
        plt.show()
    
    return image


def plot_class_distribution(
    labels_dir: str,
    class_names: List[str],
    output_path: Optional[str] = None
) -> Dict[str, int]:
    """
    Plot class distribution from YOLO labels.
    
    Args:
        labels_dir: Directory containing YOLO label files
        class_names: List of class names
        output_path: Optional path to save plot
        
    Returns:
        Dictionary with class counts
    """
    counts = {name: 0 for name in class_names}
    
    labels_dir = Path(labels_dir)
    for label_path in labels_dir.glob('*.txt'):
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    if class_id < len(class_names):
                        counts[class_names[class_id]] += 1
    
    # Plot
    plt.figure(figsize=(10, 6))
    colors = ['#ff4444', '#44ff44', '#ffaa00']
    bars = plt.bar(counts.keys(), counts.values(), color=colors[:len(counts)])
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.title('Class Distribution')
    
    # Add count labels on bars
    for bar, count in zip(bars, counts.values()):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                str(count), ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150)
    
    plt.show()
    
    return counts


def plot_training_curves(
    results_csv_path: str,
    output_path: Optional[str] = None
) -> None:
    """
    Plot training curves from YOLO training results.
    
    Args:
        results_csv_path: Path to results.csv from training
        output_path: Optional path to save plot
    """
    import pandas as pd
    
    df = pd.read_csv(results_csv_path)
    df.columns = df.columns.str.strip()  # Clean column names
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Loss curves
    ax1 = axes[0, 0]
    if 'train/box_loss' in df.columns:
        ax1.plot(df['epoch'], df['train/box_loss'], label='Box Loss', color='blue')
    if 'train/cls_loss' in df.columns:
        ax1.plot(df['epoch'], df['train/cls_loss'], label='Class Loss', color='red')
    if 'train/dfl_loss' in df.columns:
        ax1.plot(df['epoch'], df['train/dfl_loss'], label='DFL Loss', color='green')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Losses')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Validation loss
    ax2 = axes[0, 1]
    if 'val/box_loss' in df.columns:
        ax2.plot(df['epoch'], df['val/box_loss'], label='Box Loss', color='blue')
    if 'val/cls_loss' in df.columns:
        ax2.plot(df['epoch'], df['val/cls_loss'], label='Class Loss', color='red')
    if 'val/dfl_loss' in df.columns:
        ax2.plot(df['epoch'], df['val/dfl_loss'], label='DFL Loss', color='green')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Validation Losses')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # mAP curves
    ax3 = axes[1, 0]
    if 'metrics/mAP50(B)' in df.columns:
        ax3.plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP50', color='blue')
    if 'metrics/mAP50-95(B)' in df.columns:
        ax3.plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP50-95', color='red')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('mAP')
    ax3.set_title('mAP Metrics')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Precision/Recall
    ax4 = axes[1, 1]
    if 'metrics/precision(B)' in df.columns:
        ax4.plot(df['epoch'], df['metrics/precision(B)'], label='Precision', color='blue')
    if 'metrics/recall(B)' in df.columns:
        ax4.plot(df['epoch'], df['metrics/recall(B)'], label='Recall', color='red')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Score')
    ax4.set_title('Precision & Recall')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150)
    
    plt.show()


# =============================================================================
# Metrics Utilities
# =============================================================================

def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """
    Calculate IoU between two boxes.
    
    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]
        
    Returns:
        IoU value
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    union = area1 + area2 - intersection
    
    return intersection / (union + 1e-6)


def generate_confusion_matrix(
    predictions: List[Dict],
    ground_truth: List[Dict],
    num_classes: int,
    iou_threshold: float = 0.5
) -> np.ndarray:
    """
    Generate confusion matrix for object detection.
    
    Args:
        predictions: List of prediction dicts with 'boxes', 'scores', 'labels'
        ground_truth: List of ground truth dicts with 'boxes', 'labels'
        num_classes: Number of classes
        iou_threshold: IoU threshold for matching
        
    Returns:
        Confusion matrix (num_classes+1 x num_classes+1) - last row/col is background
    """
    matrix = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int32)
    
    for preds, gts in zip(predictions, ground_truth):
        pred_boxes = preds['boxes']
        pred_labels = preds['labels']
        gt_boxes = gts['boxes']
        gt_labels = gts['labels']
        
        # Track which GTs have been matched
        gt_matched = [False] * len(gt_boxes)
        
        for i, (pred_box, pred_label) in enumerate(zip(pred_boxes, pred_labels)):
            best_iou = 0
            best_gt_idx = -1
            
            for j, gt_box in enumerate(gt_boxes):
                if gt_matched[j]:
                    continue
                
                iou = calculate_iou(pred_box, gt_box)
                if iou > best_iou and iou >= iou_threshold:
                    best_iou = iou
                    best_gt_idx = j
            
            if best_gt_idx >= 0:
                gt_label = gt_labels[best_gt_idx]
                matrix[gt_label, pred_label] += 1
                gt_matched[best_gt_idx] = True
            else:
                # False positive (predicted but no matching GT)
                matrix[num_classes, pred_label] += 1
        
        # Count false negatives (GT not matched)
        for j, matched in enumerate(gt_matched):
            if not matched:
                gt_label = gt_labels[j]
                matrix[gt_label, num_classes] += 1
    
    return matrix


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: List[str],
    output_path: Optional[str] = None,
    normalize: bool = True
) -> None:
    """
    Plot confusion matrix.
    
    Args:
        matrix: Confusion matrix
        class_names: List of class names
        output_path: Optional path to save plot
        normalize: Whether to normalize the matrix
    """
    labels = class_names + ['Background']
    
    if normalize:
        matrix = matrix.astype('float') / (matrix.sum(axis=1, keepdims=True) + 1e-6)
    
    plt.figure(figsize=(10, 8))
    plt.imshow(matrix, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45, ha='right')
    plt.yticks(tick_marks, labels)
    
    fmt = '.2f' if normalize else 'd'
    thresh = matrix.max() / 2.
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            plt.text(j, i, format(matrix[i, j], fmt),
                    ha="center", va="center",
                    color="white" if matrix[i, j] > thresh else "black")
    
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150)
    
    plt.show()


# =============================================================================
# Dataset Statistics
# =============================================================================

def analyze_dataset(
    images_dir: str,
    labels_dir: str,
    class_names: List[str]
) -> Dict:
    """
    Analyze dataset statistics.
    
    Args:
        images_dir: Directory containing images
        labels_dir: Directory containing YOLO labels
        class_names: List of class names
        
    Returns:
        Dictionary with dataset statistics
    """
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    
    stats = {
        'num_images': 0,
        'num_annotations': 0,
        'class_counts': {name: 0 for name in class_names},
        'boxes_per_image': [],
        'box_sizes': [],
        'aspect_ratios': [],
        'image_sizes': []
    }
    
    for label_path in labels_dir.glob('*.txt'):
        # Find corresponding image
        img_path = None
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            candidate = images_dir / f"{label_path.stem}{ext}"
            if candidate.exists():
                img_path = candidate
                break
        
        if img_path is None:
            continue
        
        # Get image size
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        h, w = img.shape[:2]
        stats['image_sizes'].append((w, h))
        stats['num_images'] += 1
        
        # Count annotations
        num_boxes = 0
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    num_boxes += 1
                    stats['num_annotations'] += 1
                    
                    class_id = int(parts[0])
                    box_w = float(parts[3]) * w
                    box_h = float(parts[4]) * h
                    
                    if class_id < len(class_names):
                        stats['class_counts'][class_names[class_id]] += 1
                    
                    stats['box_sizes'].append((box_w, box_h))
                    stats['aspect_ratios'].append(box_w / (box_h + 1e-6))
        
        stats['boxes_per_image'].append(num_boxes)
    
    # Calculate summary statistics
    stats['avg_boxes_per_image'] = np.mean(stats['boxes_per_image']) if stats['boxes_per_image'] else 0
    stats['avg_box_size'] = np.mean([w * h for w, h in stats['box_sizes']]) if stats['box_sizes'] else 0
    stats['avg_aspect_ratio'] = np.mean(stats['aspect_ratios']) if stats['aspect_ratios'] else 0
    
    return stats


def print_dataset_stats(stats: Dict) -> None:
    """Print dataset statistics in a formatted way."""
    print("\n" + "="*60)
    print("Dataset Statistics")
    print("="*60)
    print(f"Total images: {stats['num_images']}")
    print(f"Total annotations: {stats['num_annotations']}")
    print(f"Avg boxes per image: {stats['avg_boxes_per_image']:.2f}")
    print(f"Avg box area: {stats['avg_box_size']:.0f} px²")
    print(f"Avg aspect ratio: {stats['avg_aspect_ratio']:.2f}")
    
    print("\nClass distribution:")
    for class_name, count in stats['class_counts'].items():
        pct = count / stats['num_annotations'] * 100 if stats['num_annotations'] > 0 else 0
        print(f"  {class_name}: {count} ({pct:.1f}%)")
    print("="*60)


# =============================================================================
# Main entry point for testing utilities
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Dataset utilities for corn kernel detection')
    parser.add_argument('--action', type=str, required=True,
                       choices=['analyze', 'split', 'visualize', 'convert'],
                       help='Action to perform')
    parser.add_argument('--images', type=str, help='Images directory')
    parser.add_argument('--labels', type=str, help='Labels directory')
    parser.add_argument('--output', type=str, help='Output directory/path')
    
    args = parser.parse_args()
    
    class_names = ['aflatoxin', 'healthy', 'non_aflatoxin_disease']
    
    if args.action == 'analyze' and args.images and args.labels:
        stats = analyze_dataset(args.images, args.labels, class_names)
        print_dataset_stats(stats)
    
    elif args.action == 'split' and args.images and args.labels and args.output:
        split_dataset(args.images, args.labels, args.output)
    
    else:
        print("Please provide required arguments for the selected action")
