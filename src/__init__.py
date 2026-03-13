"""
Corn Kernel Aflatoxin Detection
A deep learning pipeline for detecting aflatoxin contamination in corn kernels.

Classes:
    - aflatoxin: Corn kernels contaminated with aflatoxin
    - healthy: Healthy corn kernels
    - non_aflatoxin_disease: Corn kernels with other diseases (not aflatoxin)

Optimized for deployment on Raspberry Pi 4.
"""

from .dataset import CornKernelDataset, create_data_loaders
from .augmentations import (
    get_training_transforms,
    get_validation_transforms,
    MosaicAugmentation,
    CopyPasteAugmentation,
    MixUpAugmentation,
    CutMixAugmentation
)
from .inference import CornKernelDetector, Detection

__version__ = "1.0.0"
__author__ = "Corn Aflatoxin Detection Research Team"

CLASS_NAMES = ["aflatoxin", "healthy", "non_aflatoxin_disease"]
NUM_CLASSES = 3
