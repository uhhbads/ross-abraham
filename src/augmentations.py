"""
Corn Kernel Aflatoxin Detection - Augmentation Pipeline
Synthetic augmentation strategies optimized for corn kernel object detection.
"""

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import random
from typing import Tuple, List, Dict, Optional


def get_training_transforms(config: dict) -> A.Compose:
    """
    Create the training augmentation pipeline.
    Optimized for corn kernel aflatoxin detection with synthetic augmentation.
    
    Args:
        config: Configuration dictionary with augmentation settings
        
    Returns:
        Albumentations Compose object
    """
    aug_config = config['augmentation']
    img_size = config['model']['input_size']
    
    transforms_list = []
    
    # Geometric transforms
    transforms_list.extend([
        # Flip
        A.HorizontalFlip(p=aug_config['horizontal_flip']),
        A.VerticalFlip(p=aug_config['vertical_flip']),
        
        # Rotation
        A.Rotate(
            limit=aug_config['rotation']['limit'],
            p=aug_config['rotation']['probability'],
            border_mode=cv2.BORDER_REFLECT_101
        ) if aug_config['rotation']['enabled'] else A.NoOp(),
        
        # Affine transforms
        A.Affine(
            scale=(aug_config['scale']['min'], aug_config['scale']['max']),
            translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)},
            rotate=(-15, 15),
            shear=(-5, 5),
            p=0.3
        ),
    ])
    
    # Color augmentations (critical for corn kernel variations)
    if aug_config['color_jitter']['enabled']:
        transforms_list.append(
            A.OneOf([
                A.RandomBrightnessContrast(
                    brightness_limit=aug_config['color_jitter']['brightness'],
                    contrast_limit=aug_config['color_jitter']['contrast'],
                    p=1.0
                ),
                A.HueSaturationValue(
                    hue_shift_limit=int(aug_config['color_jitter']['hue'] * 180),
                    sat_shift_limit=int(aug_config['color_jitter']['saturation'] * 255),
                    val_shift_limit=int(aug_config['color_jitter']['brightness'] * 255),
                    p=1.0
                ),
                A.ColorJitter(
                    brightness=aug_config['color_jitter']['brightness'],
                    contrast=aug_config['color_jitter']['contrast'],
                    saturation=aug_config['color_jitter']['saturation'],
                    hue=aug_config['color_jitter']['hue'],
                    p=1.0
                ),
            ], p=aug_config['color_jitter']['probability'])
        )
    
    # Corn-specific color shifts (yellow-orange spectrum variations)
    transforms_list.append(
        A.RGBShift(
            r_shift_limit=15,
            g_shift_limit=15,
            b_shift_limit=10,
            p=0.3
        )
    )
    
    # Simulate different lighting conditions
    transforms_list.extend([
        A.RandomShadow(
            shadow_roi=(0, 0, 1, 1),
            num_shadows_lower=1,
            num_shadows_upper=2,
            shadow_dimension=5,
            p=0.2
        ),
        A.RandomToneCurve(scale=0.1, p=0.2),
    ])
    
    # Blur and noise (simulate camera variations)
    if aug_config['blur']['enabled']:
        transforms_list.append(
            A.OneOf([
                A.GaussianBlur(
                    blur_limit=aug_config['blur']['blur_limit'],
                    p=1.0
                ),
                A.MotionBlur(
                    blur_limit=aug_config['blur']['blur_limit'],
                    p=1.0
                ),
                A.MedianBlur(
                    blur_limit=5,
                    p=1.0
                ),
            ], p=aug_config['blur']['probability'])
        )
    
    if aug_config['noise']['enabled']:
        transforms_list.append(
            A.OneOf([
                A.GaussNoise(
                    var_limit=tuple(aug_config['noise']['var_limit']),
                    p=1.0
                ),
                A.ISONoise(
                    color_shift=(0.01, 0.05),
                    intensity=(0.1, 0.5),
                    p=1.0
                ),
            ], p=aug_config['noise']['probability'])
        )
    
    # Image quality variations
    transforms_list.extend([
        A.ImageCompression(quality_lower=70, quality_upper=100, p=0.1),
        A.Sharpen(alpha=(0.1, 0.3), lightness=(0.5, 1.0), p=0.2),
    ])
    
    # Final resize
    transforms_list.append(
        A.Resize(height=img_size, width=img_size, p=1.0)
    )
    
    return A.Compose(
        transforms_list,
        bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_visibility=0.3,
            min_area=100
        )
    )


def get_validation_transforms(config: dict) -> A.Compose:
    """
    Create the validation/test augmentation pipeline.
    Only resizing, no augmentation.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Albumentations Compose object
    """
    img_size = config['model']['input_size']
    
    return A.Compose(
        [
            A.Resize(height=img_size, width=img_size, p=1.0),
        ],
        bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_visibility=0.3
        )
    )


class MosaicAugmentation:
    """
    Mosaic augmentation: Combine 4 images into one training sample.
    Critical for small object detection like corn kernels.
    """
    
    def __init__(self, img_size: int = 416):
        self.img_size = img_size
    
    def __call__(
        self,
        images: List[np.ndarray],
        labels_list: List[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply mosaic augmentation.
        
        Args:
            images: List of 4 images
            labels_list: List of 4 label arrays (YOLO format)
            
        Returns:
            mosaic_image: Combined image
            mosaic_labels: Combined labels
        """
        assert len(images) == 4, "Mosaic requires exactly 4 images"
        
        mosaic_size = self.img_size * 2
        mosaic_img = np.zeros((mosaic_size, mosaic_size, 3), dtype=np.uint8)
        
        # Random center point for variety
        cx = random.randint(mosaic_size // 4, 3 * mosaic_size // 4)
        cy = random.randint(mosaic_size // 4, 3 * mosaic_size // 4)
        
        all_labels = []
        
        # Define quadrants
        positions = [
            (0, 0, cx, cy),               # top-left
            (cx, 0, mosaic_size, cy),     # top-right
            (0, cy, cx, mosaic_size),     # bottom-left
            (cx, cy, mosaic_size, mosaic_size)  # bottom-right
        ]
        
        for i, (x1, y1, x2, y2) in enumerate(positions):
            img = images[i]
            labels = labels_list[i]
            h, w = img.shape[:2]
            
            # Calculate placement
            quad_w, quad_h = x2 - x1, y2 - y1
            
            # Resize to fit quadrant
            scale = min(quad_w / w, quad_h / h)
            new_w, new_h = int(w * scale), int(h * scale)
            
            if new_w > 0 and new_h > 0:
                img_resized = cv2.resize(img, (new_w, new_h))
                
                # Place in mosaic (centered in quadrant)
                place_x = x1 + (quad_w - new_w) // 2
                place_y = y1 + (quad_h - new_h) // 2
                
                mosaic_img[place_y:place_y+new_h, place_x:place_x+new_w] = img_resized
                
                # Transform labels to mosaic coordinates
                if len(labels) > 0:
                    labels_transformed = self._transform_labels(
                        labels, w, h, new_w, new_h, 
                        place_x, place_y, mosaic_size
                    )
                    all_labels.append(labels_transformed)
        
        # Combine all labels
        if all_labels:
            all_labels = np.vstack(all_labels)
            # Filter labels outside bounds or too small
            all_labels = self._filter_labels(all_labels)
        else:
            all_labels = np.zeros((0, 5))
        
        # Resize mosaic to target size
        mosaic_img = cv2.resize(mosaic_img, (self.img_size, self.img_size))
        
        return mosaic_img, all_labels
    
    def _transform_labels(
        self,
        labels: np.ndarray,
        orig_w: int,
        orig_h: int,
        new_w: int,
        new_h: int,
        place_x: int,
        place_y: int,
        mosaic_size: int
    ) -> np.ndarray:
        """Transform labels from original image coords to mosaic coords."""
        transformed = labels.copy()
        
        # Scale factor from original to resized
        scale_x = new_w / orig_w
        scale_y = new_h / orig_h
        
        # Transform to mosaic coordinates (normalized)
        transformed[:, 1] = (labels[:, 1] * orig_w * scale_x + place_x) / mosaic_size
        transformed[:, 2] = (labels[:, 2] * orig_h * scale_y + place_y) / mosaic_size
        transformed[:, 3] = labels[:, 3] * scale_x * orig_w / mosaic_size
        transformed[:, 4] = labels[:, 4] * scale_y * orig_h / mosaic_size
        
        return transformed
    
    def _filter_labels(self, labels: np.ndarray, min_size: float = 0.01) -> np.ndarray:
        """Filter out labels that are outside bounds or too small."""
        valid = (
            (labels[:, 1] > 0) & (labels[:, 1] < 1) &  # x in bounds
            (labels[:, 2] > 0) & (labels[:, 2] < 1) &  # y in bounds
            (labels[:, 3] > min_size) &                 # width > min
            (labels[:, 4] > min_size)                   # height > min
        )
        return labels[valid]


class CopyPasteAugmentation:
    """
    Copy-Paste augmentation for object detection.
    Extracts objects from source images and pastes them into target images.
    Particularly effective for balancing rare classes (e.g., aflatoxin-infected kernels).
    """
    
    def __init__(
        self,
        max_objects: int = 5,
        scale_range: Tuple[float, float] = (0.8, 1.2),
        blend_alpha: float = 0.85
    ):
        self.max_objects = max_objects
        self.scale_range = scale_range
        self.blend_alpha = blend_alpha
    
    def __call__(
        self,
        image: np.ndarray,
        labels: np.ndarray,
        source_objects: Optional[List[Tuple[np.ndarray, int]]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply copy-paste augmentation.
        
        Args:
            image: Target image (H, W, 3)
            labels: Target labels (N, 5) in YOLO format
            source_objects: List of (crop, class_id) tuples to paste.
                           If None, uses objects from the same image.
                           
        Returns:
            augmented_image: Image with pasted objects
            augmented_labels: Updated labels including pasted objects
        """
        if len(labels) == 0:
            return image, labels
        
        h, w = image.shape[:2]
        image = image.copy()
        new_labels = labels.copy().tolist()
        
        # Extract source objects from image if not provided
        if source_objects is None:
            source_objects = self._extract_objects(image, labels)
        
        if len(source_objects) == 0:
            return image, labels
        
        # Number of objects to paste
        num_paste = random.randint(1, min(self.max_objects, len(source_objects)))
        
        for _ in range(num_paste):
            crop, class_id = random.choice(source_objects)
            
            # Random transforms
            crop = self._transform_crop(crop)
            crop_h, crop_w = crop.shape[:2]
            
            if crop_w < 5 or crop_h < 5:
                continue
            
            # Find valid paste location
            paste_x = random.randint(0, max(0, w - crop_w))
            paste_y = random.randint(0, max(0, h - crop_h))
            
            # Calculate actual paste region
            paste_x2 = min(w, paste_x + crop_w)
            paste_y2 = min(h, paste_y + crop_h)
            actual_w = paste_x2 - paste_x
            actual_h = paste_y2 - paste_y
            
            if actual_w > 5 and actual_h > 5:
                # Alpha blending for smoother edges
                crop_region = crop[:actual_h, :actual_w]
                target_region = image[paste_y:paste_y2, paste_x:paste_x2]
                
                # Create soft mask for blending
                mask = self._create_soft_mask(actual_h, actual_w)
                
                # Blend
                for c in range(3):
                    target_region[:, :, c] = (
                        mask * crop_region[:, :, c] +
                        (1 - mask) * target_region[:, :, c]
                    ).astype(np.uint8)
                
                image[paste_y:paste_y2, paste_x:paste_x2] = target_region
                
                # Add new label
                new_x_center = (paste_x + actual_w / 2) / w
                new_y_center = (paste_y + actual_h / 2) / h
                new_box_w = actual_w / w
                new_box_h = actual_h / h
                
                new_labels.append([class_id, new_x_center, new_y_center, new_box_w, new_box_h])
        
        return image, np.array(new_labels)
    
    def _extract_objects(
        self,
        image: np.ndarray,
        labels: np.ndarray
    ) -> List[Tuple[np.ndarray, int]]:
        """Extract object crops from image using labels."""
        objects = []
        h, w = image.shape[:2]
        
        for label in labels:
            class_id = int(label[0])
            x_center, y_center = label[1] * w, label[2] * h
            box_w, box_h = label[3] * w, label[4] * h
            
            x1 = int(max(0, x_center - box_w / 2))
            y1 = int(max(0, y_center - box_h / 2))
            x2 = int(min(w, x_center + box_w / 2))
            y2 = int(min(h, y_center + box_h / 2))
            
            if x2 > x1 + 5 and y2 > y1 + 5:
                crop = image[y1:y2, x1:x2].copy()
                objects.append((crop, class_id))
        
        return objects
    
    def _transform_crop(self, crop: np.ndarray) -> np.ndarray:
        """Apply random transforms to crop."""
        # Random flip
        if random.random() > 0.5:
            crop = cv2.flip(crop, 1)  # Horizontal
        if random.random() > 0.5:
            crop = cv2.flip(crop, 0)  # Vertical
        
        # Random rotation (90 degree increments)
        k = random.randint(0, 3)
        crop = np.rot90(crop, k)
        
        # Random scale
        scale = random.uniform(*self.scale_range)
        new_w = int(crop.shape[1] * scale)
        new_h = int(crop.shape[0] * scale)
        
        if new_w > 0 and new_h > 0:
            crop = cv2.resize(crop, (new_w, new_h))
        
        return crop
    
    def _create_soft_mask(self, h: int, w: int, border: int = 3) -> np.ndarray:
        """Create a soft mask for smooth blending at edges."""
        mask = np.ones((h, w), dtype=np.float32)
        
        # Fade at borders
        for i in range(min(border, h // 2)):
            alpha = (i + 1) / (border + 1)
            mask[i, :] *= alpha
            mask[h - 1 - i, :] *= alpha
        
        for j in range(min(border, w // 2)):
            alpha = (j + 1) / (border + 1)
            mask[:, j] *= alpha
            mask[:, w - 1 - j] *= alpha
        
        return mask[:, :, np.newaxis]


class MixUpAugmentation:
    """
    MixUp augmentation: Blend two images and their labels.
    """
    
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
    
    def __call__(
        self,
        img1: np.ndarray,
        labels1: np.ndarray,
        img2: np.ndarray,
        labels2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply MixUp augmentation.
        
        Args:
            img1, labels1: First image and labels
            img2, labels2: Second image and labels
            
        Returns:
            mixed_image: Blended image
            mixed_labels: Combined labels from both images
        """
        # Sample mixing coefficient
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Ensure same size
        h, w = img1.shape[:2]
        img2 = cv2.resize(img2, (w, h))
        
        # Blend images
        mixed_img = (lam * img1 + (1 - lam) * img2).astype(np.uint8)
        
        # Combine labels (keep all boxes from both images)
        mixed_labels = np.vstack([labels1, labels2]) if len(labels1) > 0 and len(labels2) > 0 \
                       else labels1 if len(labels1) > 0 else labels2
        
        return mixed_img, mixed_labels


class CutMixAugmentation:
    """
    CutMix augmentation: Cut and paste regions between images.
    """
    
    def __init__(self, beta: float = 1.0):
        self.beta = beta
    
    def __call__(
        self,
        img1: np.ndarray,
        labels1: np.ndarray,
        img2: np.ndarray,
        labels2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply CutMix augmentation.
        
        Args:
            img1, labels1: Target image and labels
            img2, labels2: Source image and labels
            
        Returns:
            cutmix_image: Image with cut region from img2
            cutmix_labels: Updated labels
        """
        h, w = img1.shape[:2]
        img2 = cv2.resize(img2, (w, h))
        
        # Sample cut ratio
        lam = np.random.beta(self.beta, self.beta)
        
        # Calculate cut dimensions
        cut_w = int(w * np.sqrt(1 - lam))
        cut_h = int(h * np.sqrt(1 - lam))
        
        # Random cut center
        cx = random.randint(0, w)
        cy = random.randint(0, h)
        
        # Cut boundaries
        x1 = max(0, cx - cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        x2 = min(w, cx + cut_w // 2)
        y2 = min(h, cy + cut_h // 2)
        
        # Apply cut
        result_img = img1.copy()
        result_img[y1:y2, x1:x2] = img2[y1:y2, x1:x2]
        
        # Filter labels based on cut region
        # Keep labels from img1 that are mostly outside cut region
        # Add labels from img2 that are mostly inside cut region
        result_labels = self._filter_labels(labels1, labels2, x1, y1, x2, y2, w, h)
        
        return result_img, result_labels
    
    def _filter_labels(
        self,
        labels1: np.ndarray,
        labels2: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
        w: int, h: int,
        threshold: float = 0.5
    ) -> np.ndarray:
        """Filter labels based on cut region overlap."""
        result = []
        
        # Keep labels from img1 outside cut region
        for label in labels1:
            cx, cy = label[1] * w, label[2] * h
            if not (x1 <= cx <= x2 and y1 <= cy <= y2):
                result.append(label)
        
        # Add labels from img2 inside cut region
        for label in labels2:
            cx, cy = label[1] * w, label[2] * h
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                result.append(label)
        
        return np.array(result) if result else np.zeros((0, 5))


def visualize_augmentation(
    image: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    output_path: Optional[str] = None
) -> np.ndarray:
    """
    Visualize augmented image with bounding boxes.
    
    Args:
        image: Image array (RGB)
        labels: Labels in YOLO format (N, 5)
        class_names: List of class names
        output_path: Optional path to save visualization
        
    Returns:
        Annotated image
    """
    img_vis = image.copy()
    h, w = img_vis.shape[:2]
    
    colors = [
        (255, 0, 0),    # Red for aflatoxin
        (0, 255, 0),    # Green for healthy
        (255, 165, 0)   # Orange for non-aflatoxin disease
    ]
    
    for label in labels:
        class_id = int(label[0])
        x_center, y_center = label[1] * w, label[2] * h
        box_w, box_h = label[3] * w, label[4] * h
        
        x1 = int(x_center - box_w / 2)
        y1 = int(y_center - box_h / 2)
        x2 = int(x_center + box_w / 2)
        y2 = int(y_center + box_h / 2)
        
        color = colors[class_id] if class_id < len(colors) else (255, 255, 255)
        
        # Draw box
        cv2.rectangle(img_vis, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        label_text = class_names[class_id] if class_id < len(class_names) else str(class_id)
        cv2.putText(
            img_vis, label_text, (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
        )
    
    if output_path:
        cv2.imwrite(output_path, cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR))
    
    return img_vis


if __name__ == "__main__":
    # Test augmentation pipeline
    import yaml
    from pathlib import Path
    
    config_path = Path(__file__).parent.parent / "configs" / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print("Creating augmentation pipelines...")
    train_transform = get_training_transforms(config)
    val_transform = get_validation_transforms(config)
    print("Augmentation pipelines created successfully!")
    
    print("\nAvailable augmentations:")
    print("- MosaicAugmentation")
    print("- CopyPasteAugmentation")
    print("- MixUpAugmentation")
    print("- CutMixAugmentation")
