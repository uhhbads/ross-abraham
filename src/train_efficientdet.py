"""
Training Script for EfficientDet-Lite
Corn Kernel Aflatoxin Detection

EfficientDet-Lite variants for Raspberry Pi 4:
- efficientdet-lite0: 320x320, fastest (~5-8 FPS on RPi4)
- efficientdet-lite1: 384x384, balanced (~3-5 FPS on RPi4)
- efficientdet-lite2: 448x448, most accurate (~2-3 FPS on RPi4)
"""

import os
import sys
import yaml
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# EfficientDet imports
try:
    from effdet import create_model, get_efficientdet_config
    from effdet.efficientdet import EfficientDet
    from effdet.bench import DetBenchTrain, DetBenchPredict
    EFFDET_AVAILABLE = True
except ImportError:
    EFFDET_AVAILABLE = False
    print("⚠️ effdet not installed. Run: pip install effdet timm")

try:
    from timm.scheduler import CosineLRScheduler
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False

# Local imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.augmentations import get_training_transforms, get_validation_transforms

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AverageMeter:
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class EfficientDetDataset(Dataset):
    """Dataset for EfficientDet-Lite training with YOLO format labels."""
    
    def __init__(
        self,
        image_dir: Path,
        label_dir: Path,
        transform=None,
        input_size: int = 320,
        num_classes: int = 3,
    ):
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.transform = transform
        self.input_size = input_size
        self.num_classes = num_classes
        self.max_objects = 50
        
        # Get image files
        self.images = sorted(
            list(self.image_dir.glob('*.jpg')) + 
            list(self.image_dir.glob('*.jpeg')) +
            list(self.image_dir.glob('*.png'))
        )
        
        logger.info(f"Found {len(self.images)} images in {image_dir}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.images[idx]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        orig_h, orig_w = image.shape[:2]
        
        # Load labels (YOLO format: class x_center y_center width height)
        label_path = self.label_dir / f"{img_path.stem}.txt"
        
        bboxes = []
        classes = []
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        x_center, y_center, w, h = map(float, parts[1:5])
                        
                        # Convert YOLO format to pixel coordinates [x1, y1, x2, y2]
                        x1 = (x_center - w/2) * orig_w
                        y1 = (y_center - h/2) * orig_h
                        x2 = (x_center + w/2) * orig_w
                        y2 = (y_center + h/2) * orig_h
                        
                        # Ensure valid coordinates
                        x1 = max(0, min(x1, orig_w))
                        y1 = max(0, min(y1, orig_h))
                        x2 = max(0, min(x2, orig_w))
                        y2 = max(0, min(y2, orig_h))
                        
                        if x2 > x1 and y2 > y1:
                            bboxes.append([x1, y1, x2, y2])
                            classes.append(cls)
        
        # Apply augmentation transforms
        if self.transform and len(bboxes) > 0:
            try:
                transformed = self.transform(
                    image=image,
                    bboxes=bboxes,
                    class_labels=classes
                )
                image = transformed['image']
                bboxes = list(transformed['bboxes'])
                classes = list(transformed['class_labels'])
            except Exception as e:
                logger.warning(f"Transform failed for {img_path}: {e}")
        
        # Resize image to input size
        scale_x = self.input_size / orig_w
        scale_y = self.input_size / orig_h
        
        image = cv2.resize(image, (self.input_size, self.input_size))
        
        # Scale bboxes to new image size
        scaled_bboxes = []
        for bbox in bboxes:
            scaled_bboxes.append([
                bbox[0] * scale_x,
                bbox[1] * scale_y,
                bbox[2] * scale_x,
                bbox[3] * scale_y
            ])
        
        # Convert to tensor
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        # Prepare target tensors (padded to max_objects)
        bbox_tensor = torch.zeros((self.max_objects, 4), dtype=torch.float32)
        cls_tensor = torch.zeros((self.max_objects,), dtype=torch.int64)
        num_objects = min(len(scaled_bboxes), self.max_objects)
        
        if num_objects > 0:
            bbox_tensor[:num_objects] = torch.tensor(scaled_bboxes[:num_objects])
            cls_tensor[:num_objects] = torch.tensor(classes[:num_objects]) + 1  # EfficientDet expects 1-indexed
        
        return {
            'image': image,
            'bbox': bbox_tensor,
            'cls': cls_tensor,
            'num_objects': num_objects,
            'img_path': str(img_path),
            'scale': (scale_x, scale_y),
        }


class EfficientDetLiteTrainer:
    """
    Trainer for EfficientDet-Lite models.
    
    Supports:
    - EfficientDet-Lite0/1/2/3/4 architectures
    - Mixed precision training (AMP)
    - Cosine annealing with warmup
    - Early stopping
    - TensorBoard logging
    """
    
    # EfficientDet-Lite configurations
    LITE_CONFIGS = {
        'efficientdet-lite0': {'image_size': 320, 'backbone': 'efficientnet_lite0'},
        'efficientdet-lite1': {'image_size': 384, 'backbone': 'efficientnet_lite1'},
        'efficientdet-lite2': {'image_size': 448, 'backbone': 'efficientnet_lite2'},
        'efficientdet-lite3': {'image_size': 512, 'backbone': 'efficientnet_lite3'},
        'efficientdet-lite4': {'image_size': 640, 'backbone': 'efficientnet_lite4'},
    }
    
    def __init__(self, config: Dict):
        """Initialize trainer with configuration."""
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Setup paths
        self.root_path = Path(config['paths']['root'])
        self.model_dir = self.root_path / config['paths']['models']
        self.output_dir = self.root_path / config['paths']['outputs']
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Training state
        self.epoch = 0
        self.best_loss = float('inf')
        self.early_stop_counter = 0
        
        # Create model
        self.model = self._create_model()
        
        # Optimizer and scheduler
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        # Mixed precision
        self.use_amp = config['training'].get('amp', True) and self.device.type == 'cuda'
        self.scaler = GradScaler() if self.use_amp else None
        
        # TensorBoard
        if config['logging'].get('tensorboard', True):
            from torch.utils.tensorboard import SummaryWriter
            log_dir = self.output_dir / 'tensorboard' / datetime.now().strftime('%Y%m%d_%H%M%S')
            self.writer = SummaryWriter(log_dir)
            logger.info(f"TensorBoard logs: {log_dir}")
        else:
            self.writer = None
        
        logger.info(f"✅ Trainer initialized")
        logger.info(f"   Device: {self.device}")
        logger.info(f"   Model: {config['model']['architecture']}")
        logger.info(f"   Input size: {config['model']['input_size']}x{config['model']['input_size']}")
        logger.info(f"   AMP: {self.use_amp}")
    
    def _create_model(self) -> nn.Module:
        """Create EfficientDet-Lite model."""
        if not EFFDET_AVAILABLE:
            raise ImportError("effdet package required. Install: pip install effdet timm")
        
        arch = self.config['model']['architecture']
        num_classes = self.config['dataset']['num_classes']
        input_size = self.config['model'].get('input_size', 320)
        
        # Map architecture name to effdet model name
        effdet_name_map = {
            'efficientdet-lite0': 'tf_efficientdet_lite0',
            'efficientdet-lite1': 'tf_efficientdet_lite1',
            'efficientdet-lite2': 'tf_efficientdet_lite2',
            'efficientdet-lite3': 'tf_efficientdet_lite3',
            'efficientdet-lite4': 'tf_efficientdet_lite4',
        }
        
        model_name = effdet_name_map.get(arch, 'tf_efficientdet_lite0')
        
        # Create model with custom number of classes
        model = create_model(
            model_name,
            bench_task='train',
            num_classes=num_classes,
            pretrained=self.config['model'].get('pretrained', True),
            image_size=[input_size, input_size],
        )
        
        model = model.to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"   Total parameters: {total_params:,}")
        logger.info(f"   Trainable: {trainable_params:,}")
        
        return model
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer based on config."""
        train_config = self.config['training']
        opt_name = train_config.get('optimizer', 'AdamW').lower()
        lr = train_config['learning_rate']
        wd = train_config.get('weight_decay', 0.0005)
        
        if opt_name == 'adamw':
            return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        elif opt_name == 'adam':
            return torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        elif opt_name == 'sgd':
            return torch.optim.SGD(self.model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
        else:
            raise ValueError(f"Unknown optimizer: {opt_name}")
    
    def _create_scheduler(self):
        """Create learning rate scheduler."""
        train_config = self.config['training']
        
        if TIMM_AVAILABLE and train_config.get('scheduler', 'cosine') == 'cosine':
            return CosineLRScheduler(
                self.optimizer,
                t_initial=train_config['epochs'],
                lr_min=train_config.get('min_lr', 1e-6),
                warmup_t=train_config.get('warmup_epochs', 3),
                warmup_lr_init=train_config['learning_rate'] * 0.01,
            )
        else:
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=train_config['epochs'],
                eta_min=train_config.get('min_lr', 1e-6)
            )
    
    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        loss_meter = AverageMeter()
        cls_loss_meter = AverageMeter()
        box_loss_meter = AverageMeter()
        
        pbar = tqdm(dataloader, desc=f"Epoch {self.epoch + 1}", ncols=100)
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            
            # Prepare targets for EfficientDet
            targets = {
                'bbox': batch['bbox'].to(self.device),
                'cls': batch['cls'].to(self.device),
            }
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    output = self.model(images, targets)
                    loss = output['loss']
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                output = self.model(images, targets)
                loss = output['loss']
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
                self.optimizer.step()
            
            # Update meters
            bs = images.size(0)
            loss_meter.update(loss.item(), bs)
            if 'class_loss' in output:
                cls_loss_meter.update(output['class_loss'].item(), bs)
            if 'box_loss' in output:
                box_loss_meter.update(output['box_loss'].item(), bs)
            
            pbar.set_postfix({
                'loss': f"{loss_meter.avg:.4f}",
                'cls': f"{cls_loss_meter.avg:.4f}",
                'box': f"{box_loss_meter.avg:.4f}",
            })
        
        return {
            'train_loss': loss_meter.avg,
            'train_cls_loss': cls_loss_meter.avg,
            'train_box_loss': box_loss_meter.avg,
        }
    
    @torch.no_grad()
    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Validate model on validation set."""
        self.model.eval()
        
        loss_meter = AverageMeter()
        
        for batch in tqdm(dataloader, desc="Validating", ncols=100):
            images = batch['image'].to(self.device)
            targets = {
                'bbox': batch['bbox'].to(self.device),
                'cls': batch['cls'].to(self.device),
            }
            
            if self.use_amp:
                with autocast():
                    output = self.model(images, targets)
            else:
                output = self.model(images, targets)
            
            loss_meter.update(output['loss'].item(), images.size(0))
        
        return {'val_loss': loss_meter.avg}
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> float:
        """Full training loop."""
        train_config = self.config['training']
        epochs = train_config['epochs']
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Starting training for {epochs} epochs")
        logger.info(f"{'='*60}\n")
        
        for epoch in range(self.epoch, epochs):
            self.epoch = epoch
            
            # Train
            train_metrics = self.train_epoch(train_loader)
            
            # Update scheduler
            if TIMM_AVAILABLE:
                self.scheduler.step(epoch)
            else:
                self.scheduler.step()
            
            # Validate
            val_metrics = self.validate(val_loader)
            
            # Current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Log
            logger.info(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train: {train_metrics['train_loss']:.4f} | "
                f"Val: {val_metrics['val_loss']:.4f} | "
                f"LR: {current_lr:.2e}"
            )
            
            # TensorBoard
            if self.writer:
                self.writer.add_scalar('Loss/train', train_metrics['train_loss'], epoch)
                self.writer.add_scalar('Loss/val', val_metrics['val_loss'], epoch)
                self.writer.add_scalar('LR', current_lr, epoch)
            
            # Save best model
            if val_metrics['val_loss'] < self.best_loss:
                self.best_loss = val_metrics['val_loss']
                self.early_stop_counter = 0
                self.save_checkpoint('best.pt')
                logger.info(f"✅ New best model saved! (val_loss: {self.best_loss:.4f})")
            else:
                self.early_stop_counter += 1
            
            # Periodic checkpoint
            if (epoch + 1) % train_config.get('save_period', 10) == 0:
                self.save_checkpoint(f'epoch_{epoch + 1}.pt')
            
            # Always save last
            self.save_checkpoint('last.pt')
            
            # Early stopping
            es_config = train_config.get('early_stopping', {})
            if es_config.get('enabled', False):
                patience = es_config.get('patience', 15)
                if self.early_stop_counter >= patience:
                    logger.info(f"⏹️ Early stopping at epoch {epoch + 1}")
                    break
        
        if self.writer:
            self.writer.close()
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Training complete! Best val_loss: {self.best_loss:.4f}")
        logger.info(f"{'='*60}")
        
        return self.best_loss
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        save_path = self.model_dir / filename
        
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_loss': self.best_loss,
            'config': self.config,
        }
        
        torch.save(checkpoint, save_path)
    
    def load_checkpoint(self, path: str):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epoch = checkpoint.get('epoch', 0) + 1
        self.best_loss = checkpoint.get('best_loss', float('inf'))
        
        logger.info(f"Loaded checkpoint from epoch {self.epoch}")


def create_dataloaders(config: Dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, val, and test dataloaders."""
    root = Path(config['paths']['root'])
    images_dir = root / config['paths']['images']
    labels_dir = root / 'dataset' / 'labels'
    
    input_size = config['model'].get('input_size', 320)
    batch_size = config['training']['batch_size']
    num_workers = config['training'].get('workers', 4)
    num_classes = config['dataset']['num_classes']
    
    # Get transforms
    train_transform = get_training_transforms(config)
    val_transform = get_validation_transforms(config)
    
    # Create datasets
    train_dataset = EfficientDetDataset(
        image_dir=images_dir / 'train',
        label_dir=labels_dir / 'train',
        transform=train_transform,
        input_size=input_size,
        num_classes=num_classes,
    )
    
    val_dataset = EfficientDetDataset(
        image_dir=images_dir / 'val',
        label_dir=labels_dir / 'val',
        transform=val_transform,
        input_size=input_size,
        num_classes=num_classes,
    )
    
    test_dataset = EfficientDetDataset(
        image_dir=images_dir / 'test',
        label_dir=labels_dir / 'test',
        transform=val_transform,
        input_size=input_size,
        num_classes=num_classes,
    )
    
    # Create loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader, test_loader


def main():
    parser = argparse.ArgumentParser(description='Train EfficientDet-Lite for Corn Kernel Detection')
    parser.add_argument('command', choices=['train', 'validate', 'export'],
                       help='Command to run')
    parser.add_argument('--config', '-c', default='configs/config.yaml',
                       help='Path to config file')
    parser.add_argument('--resume', '-r', default=None,
                       help='Checkpoint to resume from')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Override epochs')
    parser.add_argument('--batch-size', '-b', type=int, default=None,
                       help='Override batch size')
    parser.add_argument('--lr', type=float, default=None,
                       help='Override learning rate')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override settings
    if args.epochs:
        config['training']['epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.lr:
        config['training']['learning_rate'] = args.lr
    
    if args.command == 'train':
        # Create dataloaders
        train_loader, val_loader, _ = create_dataloaders(config)
        
        logger.info(f"Train samples: {len(train_loader.dataset)}")
        logger.info(f"Val samples: {len(val_loader.dataset)}")
        
        # Create trainer
        trainer = EfficientDetLiteTrainer(config)
        
        # Resume if specified
        if args.resume:
            trainer.load_checkpoint(args.resume)
        
        # Train
        trainer.train(train_loader, val_loader)
    
    elif args.command == 'validate':
        _, val_loader, _ = create_dataloaders(config)
        
        trainer = EfficientDetLiteTrainer(config)
        if args.resume:
            trainer.load_checkpoint(args.resume)
        
        metrics = trainer.validate(val_loader)
        print(f"\nValidation Results: {metrics}")
    
    elif args.command == 'export':
        print("Use src/export.py for model export")
        print("  python src/export.py --model models/best.pt --format tflite")


if __name__ == '__main__':
    main()
