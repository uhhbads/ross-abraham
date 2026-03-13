"""
Corn Kernel Aflatoxin Detection - Dataset Preparation Script
Helps prepare and organize raw images for training.

This script provides tools to:
1. Create annotation templates for labeling
2. Split dataset into train/val/test
3. Validate annotations
4. Generate dataset statistics
"""

import os
import sys
import shutil
import argparse
from pathlib import Path
import cv2
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))


def create_annotation_structure(base_dir: str):
    """
    Create folder structure for dataset annotation.
    
    Args:
        base_dir: Base dataset directory
    """
    base = Path(base_dir)
    
    # Create directories
    dirs = [
        'raw_images',           # Put raw images here for annotation
        'images/train',
        'images/val', 
        'images/test',
        'labels/train',
        'labels/val',
        'labels/test',
        'annotations'           # For COCO format if needed
    ]
    
    for d in dirs:
        (base / d).mkdir(parents=True, exist_ok=True)
    
    # Create classes file
    classes_content = """aflatoxin
healthy
non_aflatoxin_disease"""
    
    with open(base / 'classes.txt', 'w') as f:
        f.write(classes_content)
    
    # Create annotation instructions
    instructions = """# Dataset Annotation Instructions

## Classes
- **0: aflatoxin** - Corn kernels contaminated with aflatoxin (show yellow-green fluorescence, discoloration)
- **1: healthy** - Normal, healthy corn kernels
- **2: non_aflatoxin_disease** - Kernels with other diseases (mold, rot, etc. but not aflatoxin)

## Steps

### 1. Prepare Raw Images
Place your corn kernel images in the `raw_images/` folder.

### 2. Annotation Tool Setup
We recommend using **LabelImg** for annotation:
```bash
pip install labelImg
labelImg raw_images/ classes.txt
```

Or use **CVAT** online: https://cvat.org/

### 3. Annotation Format
Use YOLO format:
- One .txt file per image
- Each line: `class_id x_center y_center width height`
- All values normalized (0-1)

Example (image.txt):
```
0 0.45 0.32 0.12 0.15
1 0.78 0.65 0.10 0.12
2 0.23 0.45 0.11 0.14
```

### 4. Quality Guidelines
- Draw tight bounding boxes around each kernel
- Include partially visible kernels (>50% visible)
- Label ALL kernels in the image
- Be consistent with class assignments

### 5. After Annotation
Run the split script:
```bash
python scripts/prepare_dataset.py --action split --input raw_images --labels path/to/labels --output dataset
```

## Annotation Tips for Corn Kernels

### Aflatoxin Signs:
- Yellow-green fluorescence under UV light
- Discoloration (green/yellow patches)
- Damaged or cracked kernels with contamination

### Healthy Kernel Signs:
- Uniform yellow/golden color
- No visible damage or discoloration
- Intact kernel structure

### Non-Aflatoxin Disease Signs:
- Gray/white mold growth
- Dark spots (not yellow-green)
- Physical damage with rot
- Insect damage
"""
    
    with open(base / 'ANNOTATION_GUIDE.md', 'w') as f:
        f.write(instructions)
    
    print(f"Created annotation structure at: {base}")
    print("\nNext steps:")
    print("1. Place raw images in: raw_images/")
    print("2. Read ANNOTATION_GUIDE.md for annotation instructions")
    print("3. Use LabelImg or CVAT to annotate images")
    print("4. Run split command to organize dataset")


def validate_annotations(images_dir: str, labels_dir: str, num_classes: int = 3):
    """
    Validate YOLO format annotations.
    
    Args:
        images_dir: Directory with images
        labels_dir: Directory with label files
        num_classes: Expected number of classes
    """
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    
    issues = []
    stats = {
        'total_images': 0,
        'total_labels': 0,
        'total_boxes': 0,
        'images_without_labels': [],
        'labels_without_images': [],
        'invalid_labels': []
    }
    
    # Get all image files
    image_files = set()
    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
        for f in images_dir.glob(f'*{ext}'):
            image_files.add(f.stem)
        for f in images_dir.glob(f'*{ext.upper()}'):
            image_files.add(f.stem)
    
    stats['total_images'] = len(image_files)
    
    # Get all label files
    label_files = {f.stem for f in labels_dir.glob('*.txt')}
    stats['total_labels'] = len(label_files)
    
    # Check for mismatches
    stats['images_without_labels'] = list(image_files - label_files)
    stats['labels_without_images'] = list(label_files - image_files)
    
    # Validate each label file
    for label_path in labels_dir.glob('*.txt'):
        with open(label_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                parts = line.strip().split()
                
                if len(parts) == 0:
                    continue
                
                if len(parts) < 5:
                    stats['invalid_labels'].append(
                        f"{label_path.name}:{line_num} - Not enough values"
                    )
                    continue
                
                try:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    # Validate ranges
                    if class_id < 0 or class_id >= num_classes:
                        stats['invalid_labels'].append(
                            f"{label_path.name}:{line_num} - Invalid class_id: {class_id}"
                        )
                    
                    if not (0 <= x_center <= 1 and 0 <= y_center <= 1):
                        stats['invalid_labels'].append(
                            f"{label_path.name}:{line_num} - Center out of range"
                        )
                    
                    if not (0 < width <= 1 and 0 < height <= 1):
                        stats['invalid_labels'].append(
                            f"{label_path.name}:{line_num} - Invalid size"
                        )
                    
                    stats['total_boxes'] += 1
                    
                except ValueError as e:
                    stats['invalid_labels'].append(
                        f"{label_path.name}:{line_num} - Parse error: {e}"
                    )
    
    # Print report
    print("\n" + "="*60)
    print("Annotation Validation Report")
    print("="*60)
    print(f"Total images: {stats['total_images']}")
    print(f"Total label files: {stats['total_labels']}")
    print(f"Total bounding boxes: {stats['total_boxes']}")
    
    if stats['images_without_labels']:
        print(f"\n⚠️  Images without labels ({len(stats['images_without_labels'])}):")
        for img in stats['images_without_labels'][:10]:
            print(f"   - {img}")
        if len(stats['images_without_labels']) > 10:
            print(f"   ... and {len(stats['images_without_labels']) - 10} more")
    
    if stats['labels_without_images']:
        print(f"\n⚠️  Labels without images ({len(stats['labels_without_images'])}):")
        for lbl in stats['labels_without_images'][:10]:
            print(f"   - {lbl}")
    
    if stats['invalid_labels']:
        print(f"\n❌ Invalid labels ({len(stats['invalid_labels'])}):")
        for issue in stats['invalid_labels'][:10]:
            print(f"   - {issue}")
        if len(stats['invalid_labels']) > 10:
            print(f"   ... and {len(stats['invalid_labels']) - 10} more")
    
    if not stats['images_without_labels'] and not stats['labels_without_images'] and not stats['invalid_labels']:
        print("\n✅ All annotations are valid!")
    
    print("="*60)
    
    return stats


def split_and_organize(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42
):
    """
    Split dataset and organize into YOLO format structure.
    
    Args:
        images_dir: Source images directory
        labels_dir: Source labels directory  
        output_dir: Output base directory
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        seed: Random seed
    """
    from utils import split_dataset
    
    split_dataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        output_dir=output_dir,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed
    )


def generate_sample_labels(images_dir: str, output_dir: str):
    """
    Generate empty label files for all images (for manual annotation).
    
    Args:
        images_dir: Directory with images
        output_dir: Output directory for label files
    """
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    count = 0
    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
        for img_path in images_dir.glob(f'*{ext}'):
            label_path = output_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                label_path.touch()
                count += 1
        for img_path in images_dir.glob(f'*{ext.upper()}'):
            label_path = output_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                label_path.touch()
                count += 1
    
    print(f"Created {count} empty label files in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Dataset Preparation Tool')
    
    parser.add_argument('--action', type=str, required=True,
                       choices=['setup', 'validate', 'split', 'generate-labels'],
                       help='Action to perform')
    parser.add_argument('--input', type=str, help='Input directory (images)')
    parser.add_argument('--labels', type=str, help='Labels directory')
    parser.add_argument('--output', type=str, default='dataset', help='Output directory')
    parser.add_argument('--train-ratio', type=float, default=0.7)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--test-ratio', type=float, default=0.1)
    
    args = parser.parse_args()
    
    if args.action == 'setup':
        create_annotation_structure(args.output)
    
    elif args.action == 'validate':
        if not args.input or not args.labels:
            print("Error: --input and --labels required for validate")
            return
        validate_annotations(args.input, args.labels)
    
    elif args.action == 'split':
        if not args.input or not args.labels:
            print("Error: --input and --labels required for split")
            return
        split_and_organize(
            args.input, args.labels, args.output,
            args.train_ratio, args.val_ratio, args.test_ratio
        )
    
    elif args.action == 'generate-labels':
        if not args.input:
            print("Error: --input required for generate-labels")
            return
        generate_sample_labels(args.input, args.output)


if __name__ == "__main__":
    main()
