"""
Corn Kernel Aflatoxin Detection - Dataset Module
Custom dataset class for loading and processing corn kernel images with YOLO format annotations.
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import yaml
import random
from typing import Tuple, List, Dict, Optional, Callable


class CornKernelDataset(Dataset):
    """
    Custom Dataset for corn kernel aflatoxin detection.
    Supports YOLO format annotations with synthetic augmentation.
    
    YOLO format: class_id x_center y_center width height (normalized 0-1)
    """
    
    # Class mapping
    CLASS_NAMES = ["aflatoxin", "healthy", "non_aflatoxin_disease"]
    NUM_CLASSES = 3
    
    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        img_size: int = 416,
        augment: bool = True,
        transform: Optional[Callable] = None,
        mosaic: bool = True,
        copy_paste: bool = True,
        mosaic_prob: float = 0.5,
        copy_paste_prob: float = 0.3
    ):
        """
        Initialize the dataset.
        
        Args:
            images_dir: Path to images directory
            labels_dir: Path to YOLO format labels directory
            img_size: Target image size (square)
            augment: Whether to apply augmentation
            transform: Albumentations transform pipeline
            mosaic: Enable mosaic augmentation
            copy_paste: Enable copy-paste augmentation
            mosaic_prob: Probability of applying mosaic
            copy_paste_prob: Probability of applying copy-paste
        """
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.img_size = img_size
        self.augment = augment
        self.transform = transform
        self.mosaic = mosaic and augment
        self.copy_paste = copy_paste and augment
        self.mosaic_prob = mosaic_prob
        self.copy_paste_prob = copy_paste_prob
        
        # Get all image files
        self.image_files = self._get_image_files()
        
        # Cache for copy-paste: store individual kernel crops
        self.kernel_cache = []
        
        print(f"Loaded {len(self.image_files)} images from {images_dir}")
    
    def _get_image_files(self) -> List[Path]:
        """Get all valid image files with corresponding labels."""
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_files = []
        
        for ext in valid_extensions:
            image_files.extend(self.images_dir.glob(f'*{ext}'))
            image_files.extend(self.images_dir.glob(f'*{ext.upper()}'))
        
        # Filter to only images with labels
        valid_images = []
        for img_path in image_files:
            label_path = self.labels_dir / f"{img_path.stem}.txt"
            if label_path.exists():
                valid_images.append(img_path)
        
        return sorted(valid_images)
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample.
        
        Returns:
            image: Tensor of shape (3, img_size, img_size)
            labels: Tensor of shape (N, 5) - [class_id, x_center, y_center, width, height]
        """
        # Decide augmentation strategy
        if self.augment and self.mosaic and random.random() < self.mosaic_prob:
            image, labels = self._load_mosaic(idx)
        else:
            image, labels = self._load_image_and_labels(idx)
        
        # Apply copy-paste augmentation
        if self.augment and self.copy_paste and random.random() < self.copy_paste_prob:
            image, labels = self._apply_copy_paste(image, labels)
        
        # Apply albumentations transforms
        if self.transform is not None:
            transformed = self.transform(
                image=image,
                bboxes=labels[:, 1:] if len(labels) > 0 else [],
                class_labels=labels[:, 0].tolist() if len(labels) > 0 else []
            )
            image = transformed['image']
            
            if len(transformed['bboxes']) > 0:
                bboxes = np.array(transformed['bboxes'])
                class_labels = np.array(transformed['class_labels']).reshape(-1, 1)
                labels = np.hstack([class_labels, bboxes])
            else:
                labels = np.zeros((0, 5))
        
        # Resize image
        image = cv2.resize(image, (self.img_size, self.img_size))
        
        # Convert to tensor (HWC -> CHW)
        image = image.transpose(2, 0, 1)  # HWC to CHW
        image = torch.from_numpy(image).float() / 255.0
        
        # Convert labels to tensor
        labels = torch.from_numpy(labels).float()
        
        return image, labels
    
    def _load_image_and_labels(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Load a single image and its labels."""
        img_path = self.image_files[idx]
        label_path = self.labels_dir / f"{img_path.stem}.txt"
        
        # Load image
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load labels (YOLO format)
        labels = []
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        labels.append([class_id, x_center, y_center, width, height])
        
        labels = np.array(labels) if labels else np.zeros((0, 5))
        
        return image, labels
    
    def _load_mosaic(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply mosaic augmentation - combine 4 images into one.
        Critical for small object detection like corn kernels.
        """
        indices = [idx] + random.sample(range(len(self)), 3)
        
        mosaic_size = self.img_size * 2
        mosaic_img = np.zeros((mosaic_size, mosaic_size, 3), dtype=np.uint8)
        
        # Random center point
        cx = random.randint(mosaic_size // 4, 3 * mosaic_size // 4)
        cy = random.randint(mosaic_size // 4, 3 * mosaic_size // 4)
        
        all_labels = []
        
        # Define quadrants
        positions = [
            (0, 0, cx, cy),           # top-left
            (cx, 0, mosaic_size, cy),  # top-right
            (0, cy, cx, mosaic_size),  # bottom-left
            (cx, cy, mosaic_size, mosaic_size)  # bottom-right
        ]
        
        for i, (x1, y1, x2, y2) in enumerate(positions):
            image, labels = self._load_image_and_labels(indices[i])
            h, w = image.shape[:2]
            
            # Calculate placement
            quad_w, quad_h = x2 - x1, y2 - y1
            
            # Resize to fit quadrant
            scale = min(quad_w / w, quad_h / h)
            new_w, new_h = int(w * scale), int(h * scale)
            
            image_resized = cv2.resize(image, (new_w, new_h))
            
            # Place in mosaic
            place_x = x1 + (quad_w - new_w) // 2
            place_y = y1 + (quad_h - new_h) // 2
            
            mosaic_img[place_y:place_y+new_h, place_x:place_x+new_w] = image_resized
            
            # Transform labels to mosaic coordinates
            if len(labels) > 0:
                # Convert from normalized to pixel coordinates
                labels_pixel = labels.copy()
                labels_pixel[:, 1] = labels[:, 1] * new_w + place_x  # x_center
                labels_pixel[:, 2] = labels[:, 2] * new_h + place_y  # y_center
                labels_pixel[:, 3] = labels[:, 3] * new_w  # width
                labels_pixel[:, 4] = labels[:, 4] * new_h  # height
                
                # Normalize to mosaic size
                labels_pixel[:, 1] /= mosaic_size
                labels_pixel[:, 2] /= mosaic_size
                labels_pixel[:, 3] /= mosaic_size
                labels_pixel[:, 4] /= mosaic_size
                
                all_labels.append(labels_pixel)
        
        # Combine all labels
        if all_labels:
            all_labels = np.vstack(all_labels)
            # Filter labels outside bounds
            valid = (all_labels[:, 1] > 0) & (all_labels[:, 1] < 1) & \
                    (all_labels[:, 2] > 0) & (all_labels[:, 2] < 1)
            all_labels = all_labels[valid]
        else:
            all_labels = np.zeros((0, 5))
        
        # Resize mosaic to target size
        mosaic_img = cv2.resize(mosaic_img, (self.img_size, self.img_size))
        
        return mosaic_img, all_labels
    
    def _apply_copy_paste(
        self, 
        image: np.ndarray, 
        labels: np.ndarray,
        max_objects: int = 5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply copy-paste augmentation.
        Extract kernel regions and paste them into new locations.
        """
        if len(labels) == 0:
            return image, labels
        
        h, w = image.shape[:2]
        new_labels = labels.copy().tolist()
        
        # Number of objects to paste
        num_paste = random.randint(1, min(max_objects, len(labels)))
        
        for _ in range(num_paste):
            # Select random existing kernel to copy
            src_idx = random.randint(0, len(labels) - 1)
            src_label = labels[src_idx]
            
            class_id = int(src_label[0])
            x_center, y_center = src_label[1] * w, src_label[2] * h
            box_w, box_h = src_label[3] * w, src_label[4] * h
            
            # Extract kernel region
            x1 = int(max(0, x_center - box_w / 2))
            y1 = int(max(0, y_center - box_h / 2))
            x2 = int(min(w, x_center + box_w / 2))
            y2 = int(min(h, y_center + box_h / 2))
            
            if x2 <= x1 or y2 <= y1:
                continue
            
            kernel_crop = image[y1:y2, x1:x2].copy()
            crop_h, crop_w = kernel_crop.shape[:2]
            
            # Random transform
            if random.random() > 0.5:
                kernel_crop = cv2.flip(kernel_crop, 1)  # Horizontal flip
            if random.random() > 0.5:
                kernel_crop = cv2.flip(kernel_crop, 0)  # Vertical flip
            
            # Random scale
            scale = random.uniform(0.8, 1.2)
            new_crop_w = int(crop_w * scale)
            new_crop_h = int(crop_h * scale)
            kernel_crop = cv2.resize(kernel_crop, (new_crop_w, new_crop_h))
            
            # Random paste location
            paste_x = random.randint(0, max(0, w - new_crop_w))
            paste_y = random.randint(0, max(0, h - new_crop_h))
            
            # Paste with blending
            paste_x2 = min(w, paste_x + new_crop_w)
            paste_y2 = min(h, paste_y + new_crop_h)
            actual_w = paste_x2 - paste_x
            actual_h = paste_y2 - paste_y
            
            if actual_w > 0 and actual_h > 0:
                # Alpha blending for smoother edges
                alpha = 0.85
                image[paste_y:paste_y2, paste_x:paste_x2] = \
                    cv2.addWeighted(
                        image[paste_y:paste_y2, paste_x:paste_x2], 
                        1 - alpha,
                        kernel_crop[:actual_h, :actual_w], 
                        alpha, 
                        0
                    )
                
                # Add new label
                new_x_center = (paste_x + actual_w / 2) / w
                new_y_center = (paste_y + actual_h / 2) / h
                new_box_w = actual_w / w
                new_box_h = actual_h / h
                
                new_labels.append([class_id, new_x_center, new_y_center, new_box_w, new_box_h])
        
        return image, np.array(new_labels)
    
    def cache_kernels_for_copy_paste(self, num_samples: int = 100):
        """
        Pre-cache kernel crops for faster copy-paste augmentation.
        Call this before training to speed up data loading.
        """
        self.kernel_cache = []
        
        for idx in random.sample(range(len(self)), min(num_samples, len(self))):
            image, labels = self._load_image_and_labels(idx)
            h, w = image.shape[:2]
            
            for label in labels:
                class_id = int(label[0])
                x_center, y_center = label[1] * w, label[2] * h
                box_w, box_h = label[3] * w, label[4] * h
                
                x1 = int(max(0, x_center - box_w / 2))
                y1 = int(max(0, y_center - box_h / 2))
                x2 = int(min(w, x_center + box_w / 2))
                y2 = int(min(h, y_center + box_h / 2))
                
                if x2 > x1 and y2 > y1:
                    kernel_crop = image[y1:y2, x1:x2].copy()
                    self.kernel_cache.append((kernel_crop, class_id))
        
        print(f"Cached {len(self.kernel_cache)} kernel crops for copy-paste augmentation")


def create_data_loaders(
    config: dict,
    transform_train=None,
    transform_val=None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test data loaders.
    
    Args:
        config: Configuration dictionary
        transform_train: Albumentations transform for training
        transform_val: Albumentations transform for validation/test
        
    Returns:
        train_loader, val_loader, test_loader
    """
    root = Path(config['paths']['root'])
    img_size = config['model']['input_size']
    batch_size = config['training']['batch_size']
    workers = config['training']['workers']
    
    aug_config = config['augmentation']
    
    # Create datasets
    train_dataset = CornKernelDataset(
        images_dir=root / config['paths']['images'] / 'train',
        labels_dir=root / config['paths']['annotations'] / 'train',
        img_size=img_size,
        augment=True,
        transform=transform_train,
        mosaic=aug_config['mosaic']['enabled'],
        copy_paste=aug_config['copy_paste']['enabled'],
        mosaic_prob=aug_config['mosaic']['probability'],
        copy_paste_prob=aug_config['copy_paste']['probability']
    )
    
    val_dataset = CornKernelDataset(
        images_dir=root / config['paths']['images'] / 'val',
        labels_dir=root / config['paths']['annotations'] / 'val',
        img_size=img_size,
        augment=False,
        transform=transform_val,
        mosaic=False,
        copy_paste=False
    )
    
    test_dataset = CornKernelDataset(
        images_dir=root / config['paths']['images'] / 'test',
        labels_dir=root / config['paths']['annotations'] / 'test',
        img_size=img_size,
        augment=False,
        transform=transform_val,
        mosaic=False,
        copy_paste=False
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    return train_loader, val_loader, test_loader


def collate_fn(batch):
    """
    Custom collate function for variable number of objects per image.
    """
    images = []
    labels = []
    
    for img, lbl in batch:
        images.append(img)
        labels.append(lbl)
    
    images = torch.stack(images, dim=0)
    
    return images, labels


if __name__ == "__main__":
    # Test dataset loading
    import yaml
    
    config_path = Path(__file__).parent.parent / "configs" / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print("Testing CornKernelDataset...")
    print(f"Classes: {CornKernelDataset.CLASS_NAMES}")
