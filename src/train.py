"""
Corn Kernel Aflatoxin Detection - Training Script
YOLOv8n training with synthetic augmentation for Raspberry Pi 4 deployment.
"""

import os
import sys
import yaml
import torch
import argparse
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_dataset_yaml(config: dict, output_path: str) -> str:
    """
    Create YOLO format dataset configuration file.
    
    Args:
        config: Main configuration dictionary
        output_path: Path to save dataset.yaml
        
    Returns:
        Path to created dataset.yaml
    """
    root = Path(config['paths']['root'])
    
    dataset_config = {
        'path': str(root / config['paths']['dataset']),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': config['dataset']['num_classes'],
        'names': config['dataset']['class_names']
    }
    
    yaml_path = Path(output_path) / 'dataset.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)
    
    print(f"Created dataset configuration: {yaml_path}")
    return str(yaml_path)


def setup_training_args(config: dict) -> dict:
    """
    Setup YOLOv8 training arguments from config.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Dictionary of training arguments
    """
    train_config = config['training']
    aug_config = config['augmentation']
    model_config = config['model']
    
    args = {
        # Basic training params
        'epochs': train_config['epochs'],
        'batch': train_config['batch_size'],
        'imgsz': model_config['input_size'],
        
        # Optimizer
        'optimizer': train_config['optimizer'],
        'lr0': train_config['learning_rate'],
        'lrf': train_config['min_lr'] / train_config['learning_rate'],  # Final LR ratio
        'weight_decay': train_config['weight_decay'],
        'warmup_epochs': train_config['warmup_epochs'],
        
        # Augmentation settings
        'hsv_h': aug_config['color_jitter']['hue'] if aug_config['color_jitter']['enabled'] else 0,
        'hsv_s': aug_config['color_jitter']['saturation'] if aug_config['color_jitter']['enabled'] else 0,
        'hsv_v': aug_config['color_jitter']['brightness'] if aug_config['color_jitter']['enabled'] else 0,
        'degrees': aug_config['rotation']['limit'] if aug_config['rotation']['enabled'] else 0,
        'flipud': aug_config['vertical_flip'],
        'fliplr': aug_config['horizontal_flip'],
        'mosaic': aug_config['mosaic']['probability'] if aug_config['mosaic']['enabled'] else 0,
        'mixup': aug_config['mixup']['probability'] if aug_config['mixup']['enabled'] else 0,
        'copy_paste': aug_config['copy_paste']['probability'] if aug_config['copy_paste']['enabled'] else 0,
        'scale': aug_config['scale']['max'] - 1.0,  # Scale augmentation
        
        # Model settings
        'conf': model_config['conf_threshold'],
        'iou': model_config['iou_threshold'],
        'max_det': model_config['max_detections'],
        
        # Training settings
        'patience': train_config['early_stopping']['patience'] if train_config['early_stopping']['enabled'] else 0,
        'save_period': train_config['save_period'],
        'amp': train_config['amp'],
        'workers': train_config['workers'],
        
        # Misc
        'verbose': True,
        'seed': 42,
        'deterministic': True,
        'plots': True,
    }
    
    return args


def train(
    config_path: str = None,
    resume: str = None,
    device: str = None
):
    """
    Main training function.
    
    Args:
        config_path: Path to configuration file
        resume: Path to checkpoint to resume from
        device: Device to use (cuda, cpu, or specific GPU)
    """
    # Load configuration
    if config_path is None:
        config_path = Path(__file__).parent.parent / 'configs' / 'config.yaml'
    
    config = load_config(config_path)
    root = Path(config['paths']['root'])
    
    # Setup device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\n{'='*60}")
    print("Corn Kernel Aflatoxin Detection - Training")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Model: {config['model']['architecture']}")
    print(f"Input size: {config['model']['input_size']}x{config['model']['input_size']}")
    print(f"Classes: {config['dataset']['class_names']}")
    print(f"{'='*60}\n")
    
    # Create dataset.yaml
    dataset_yaml = create_dataset_yaml(config, root / config['paths']['dataset'])
    
    # Initialize model
    if resume:
        print(f"Resuming from checkpoint: {resume}")
        model = YOLO(resume)
    else:
        # Load pretrained YOLOv8n
        model_name = config['model']['architecture']
        if config['model']['pretrained']:
            print(f"Loading pretrained {model_name}...")
            model = YOLO(f'{model_name}.pt')
        else:
            print(f"Creating {model_name} from scratch...")
            model = YOLO(f'{model_name}.yaml')
    
    # Setup training arguments
    train_args = setup_training_args(config)
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    project_name = root / config['paths']['outputs']
    run_name = f'train_{timestamp}'
    
    # Train
    print("\nStarting training...")
    print(f"Output directory: {project_name / run_name}")
    
    results = model.train(
        data=dataset_yaml,
        device=device,
        project=str(project_name),
        name=run_name,
        exist_ok=True,
        **train_args
    )
    
    # Save final model
    final_model_path = root / config['paths']['models'] / f'corn_aflatoxin_{timestamp}.pt'
    model.save(str(final_model_path))
    print(f"\nFinal model saved to: {final_model_path}")
    
    # Print training summary
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"Best mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.4f}")
    print(f"Best mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
    print(f"Model saved: {final_model_path}")
    print("="*60)
    
    return results, model


def validate(
    model_path: str,
    config_path: str = None,
    device: str = None,
    split: str = 'val'
):
    """
    Validate a trained model.
    
    Args:
        model_path: Path to trained model
        config_path: Path to configuration file
        device: Device to use
        split: Dataset split to validate on ('val' or 'test')
    """
    # Load configuration
    if config_path is None:
        config_path = Path(__file__).parent.parent / 'configs' / 'config.yaml'
    
    config = load_config(config_path)
    root = Path(config['paths']['root'])
    
    # Setup device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create dataset.yaml
    dataset_yaml = create_dataset_yaml(config, root / config['paths']['dataset'])
    
    # Load model
    model = YOLO(model_path)
    
    # Validate
    print(f"\nValidating on {split} set...")
    results = model.val(
        data=dataset_yaml,
        split=split,
        device=device,
        imgsz=config['model']['input_size'],
        conf=config['model']['conf_threshold'],
        iou=config['model']['iou_threshold'],
        verbose=True,
        plots=True
    )
    
    # Print results
    print("\n" + "="*60)
    print(f"Validation Results ({split})")
    print("="*60)
    
    # Per-class results
    class_names = config['dataset']['class_names']
    for i, name in enumerate(class_names):
        print(f"\n{name}:")
        print(f"  Precision: {results.box.p[i]:.4f}")
        print(f"  Recall: {results.box.r[i]:.4f}")
        print(f"  mAP50: {results.box.ap50[i]:.4f}")
    
    print("\n" + "-"*40)
    print(f"Overall mAP50: {results.box.map50:.4f}")
    print(f"Overall mAP50-95: {results.box.map:.4f}")
    print("="*60)
    
    return results


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Train Corn Kernel Aflatoxin Detection Model')
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--config', type=str, default=None, help='Path to config file')
    train_parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    train_parser.add_argument('--device', type=str, default=None, help='Device to use (cuda/cpu)')
    
    # Validate command
    val_parser = subparsers.add_parser('validate', help='Validate a trained model')
    val_parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    val_parser.add_argument('--config', type=str, default=None, help='Path to config file')
    val_parser.add_argument('--device', type=str, default=None, help='Device to use')
    val_parser.add_argument('--split', type=str, default='val', choices=['val', 'test'], help='Dataset split')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train(
            config_path=args.config,
            resume=args.resume,
            device=args.device
        )
    elif args.command == 'validate':
        validate(
            model_path=args.model,
            config_path=args.config,
            device=args.device,
            split=args.split
        )
    else:
        # Default: run training
        print("No command specified. Running training...")
        train()


if __name__ == "__main__":
    main()
