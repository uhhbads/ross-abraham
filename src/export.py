"""
Corn Kernel Aflatoxin Detection - Model Export Module
Export trained models to ONNX and TFLite formats for Raspberry Pi 4 deployment.
"""

import os
import sys
import yaml
import argparse
import numpy as np
from pathlib import Path
from typing import Optional, List
from datetime import datetime


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def export_to_onnx(
    model_path: str,
    output_path: Optional[str] = None,
    input_size: int = 416,
    opset: int = 13,
    simplify: bool = True,
    dynamic: bool = False
) -> str:
    """
    Export PyTorch model to ONNX format.
    
    Args:
        model_path: Path to PyTorch model (.pt)
        output_path: Output ONNX file path
        input_size: Model input size
        opset: ONNX opset version
        simplify: Whether to simplify the ONNX model
        dynamic: Whether to use dynamic batch size
        
    Returns:
        Path to exported ONNX model
    """
    from ultralytics import YOLO
    
    print(f"\n{'='*60}")
    print("Exporting to ONNX")
    print(f"{'='*60}")
    print(f"Input model: {model_path}")
    print(f"Input size: {input_size}x{input_size}")
    print(f"ONNX opset: {opset}")
    print(f"Simplify: {simplify}")
    
    # Load model
    model = YOLO(model_path)
    
    # Determine output path
    if output_path is None:
        output_path = str(Path(model_path).with_suffix('.onnx'))
    
    # Export
    model.export(
        format='onnx',
        imgsz=input_size,
        opset=opset,
        simplify=simplify,
        dynamic=dynamic
    )
    
    # Move to desired output path if different
    exported_path = str(Path(model_path).with_suffix('.onnx'))
    if exported_path != output_path:
        import shutil
        shutil.move(exported_path, output_path)
    
    print(f"\nExported ONNX model: {output_path}")
    print(f"File size: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")
    
    return output_path


def export_to_tflite(
    model_path: str,
    output_path: Optional[str] = None,
    input_size: int = 416,
    quantization: str = 'int8',
    calibration_images_dir: Optional[str] = None,
    num_calibration_images: int = 100
) -> str:
    """
    Export model to TensorFlow Lite format with optional quantization.
    
    Args:
        model_path: Path to model file (.pt or .onnx)
        output_path: Output TFLite file path
        input_size: Model input size
        quantization: Quantization type ('fp32', 'fp16', 'int8')
        calibration_images_dir: Directory with calibration images (for INT8)
        num_calibration_images: Number of images to use for calibration
        
    Returns:
        Path to exported TFLite model
    """
    from ultralytics import YOLO
    
    print(f"\n{'='*60}")
    print("Exporting to TensorFlow Lite")
    print(f"{'='*60}")
    print(f"Input model: {model_path}")
    print(f"Input size: {input_size}x{input_size}")
    print(f"Quantization: {quantization}")
    
    # Load model
    model = YOLO(model_path)
    
    # Determine output path
    if output_path is None:
        suffix = f'_{quantization}.tflite'
        output_path = str(Path(model_path).with_suffix('')) + suffix
    
    # Set quantization options
    if quantization == 'int8':
        int8 = True
        half = False
    elif quantization == 'fp16':
        int8 = False
        half = True
    else:  # fp32
        int8 = False
        half = False
    
    # Export
    model.export(
        format='tflite',
        imgsz=input_size,
        int8=int8,
        half=half
    )
    
    # Find exported file and move to desired location
    exported_path = str(Path(model_path).with_suffix('')) + '_saved_model/model_float32.tflite'
    if quantization == 'int8':
        exported_path = str(Path(model_path).with_suffix('')) + '_saved_model/model_int8.tflite'
    elif quantization == 'fp16':
        exported_path = str(Path(model_path).with_suffix('')) + '_saved_model/model_float16.tflite'
    
    # Alternative: Ultralytics may export directly
    alt_exported = str(Path(model_path).with_suffix('.tflite'))
    if os.path.exists(alt_exported):
        exported_path = alt_exported
    
    if os.path.exists(exported_path) and exported_path != output_path:
        import shutil
        shutil.move(exported_path, output_path)
    elif not os.path.exists(output_path):
        # Try to find the exported file
        model_dir = Path(model_path).parent
        for f in model_dir.rglob('*.tflite'):
            import shutil
            shutil.move(str(f), output_path)
            break
    
    if os.path.exists(output_path):
        print(f"\nExported TFLite model: {output_path}")
        print(f"File size: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")
    else:
        print(f"\nWarning: TFLite export may require additional steps")
        print(f"Check the model directory for .tflite files")
    
    return output_path


def export_to_ncnn(
    model_path: str,
    output_dir: Optional[str] = None,
    input_size: int = 416
) -> str:
    """
    Export model to ncnn format (best for Raspberry Pi 4).
    
    Args:
        model_path: Path to model file (.pt or .onnx)
        output_dir: Output directory for ncnn files
        input_size: Model input size
        
    Returns:
        Path to output directory
    """
    from ultralytics import YOLO
    
    print(f"\n{'='*60}")
    print("Exporting to ncnn")
    print(f"{'='*60}")
    print(f"Input model: {model_path}")
    print(f"Input size: {input_size}x{input_size}")
    
    # Load model
    model = YOLO(model_path)
    
    # Export
    model.export(
        format='ncnn',
        imgsz=input_size
    )
    
    # Find exported directory
    if output_dir is None:
        output_dir = str(Path(model_path).with_suffix('')) + '_ncnn_model'
    
    print(f"\nExported ncnn model directory: {output_dir}")
    print("Files: model.param, model.bin")
    
    return output_dir


def quantize_onnx_int8(
    onnx_path: str,
    output_path: Optional[str] = None,
    calibration_images_dir: Optional[str] = None,
    num_calibration_images: int = 100
) -> str:
    """
    Quantize ONNX model to INT8.
    
    Args:
        onnx_path: Path to ONNX model
        output_path: Output path for quantized model
        calibration_images_dir: Directory with calibration images
        num_calibration_images: Number of calibration images
        
    Returns:
        Path to quantized model
    """
    import onnx
    from onnxruntime.quantization import quantize_dynamic, QuantType
    
    print(f"\n{'='*60}")
    print("Quantizing ONNX to INT8")
    print(f"{'='*60}")
    
    if output_path is None:
        output_path = str(Path(onnx_path).with_suffix('')) + '_int8.onnx'
    
    # Dynamic quantization (no calibration data needed)
    quantize_dynamic(
        onnx_path,
        output_path,
        weight_type=QuantType.QInt8
    )
    
    print(f"\nQuantized model: {output_path}")
    print(f"Original size: {os.path.getsize(onnx_path) / 1024 / 1024:.2f} MB")
    print(f"Quantized size: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")
    
    return output_path


def verify_exported_model(
    model_path: str,
    test_image_path: Optional[str] = None,
    input_size: int = 416
):
    """
    Verify exported model by running inference.
    
    Args:
        model_path: Path to exported model
        test_image_path: Path to test image
        input_size: Model input size
    """
    import cv2
    
    print(f"\n{'='*60}")
    print("Verifying Exported Model")
    print(f"{'='*60}")
    print(f"Model: {model_path}")
    
    suffix = Path(model_path).suffix.lower()
    
    # Create dummy input if no test image
    if test_image_path and os.path.exists(test_image_path):
        image = cv2.imread(test_image_path)
        image = cv2.resize(image, (input_size, input_size))
    else:
        image = np.random.randint(0, 255, (input_size, input_size, 3), dtype=np.uint8)
    
    # Preprocess
    input_data = image.astype(np.float32) / 255.0
    input_data = input_data.transpose(2, 0, 1)  # HWC to CHW
    input_data = np.expand_dims(input_data, 0)  # Add batch
    
    if suffix == '.onnx':
        import onnxruntime as ort
        
        session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        
        # Run inference
        import time
        times = []
        for _ in range(10):
            start = time.perf_counter()
            outputs = session.run(None, {input_name: input_data})
            times.append((time.perf_counter() - start) * 1000)
        
        print(f"\nONNX Runtime inference:")
        print(f"  Output shape: {outputs[0].shape}")
        print(f"  Mean time: {np.mean(times):.2f} ms")
        print(f"  Std time: {np.std(times):.2f} ms")
        
    elif suffix == '.tflite':
        try:
            import tflite_runtime.interpreter as tflite
        except ImportError:
            import tensorflow as tf
            tflite = tf.lite
        
        interpreter = tflite.Interpreter(model_path=model_path, num_threads=4)
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Check input type
        if input_details[0]['dtype'] == np.uint8:
            input_data = (input_data * 255).astype(np.uint8)
        
        # Run inference
        import time
        times = []
        for _ in range(10):
            start = time.perf_counter()
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()
            output = interpreter.get_tensor(output_details[0]['index'])
            times.append((time.perf_counter() - start) * 1000)
        
        print(f"\nTFLite inference:")
        print(f"  Input dtype: {input_details[0]['dtype']}")
        print(f"  Output shape: {output.shape}")
        print(f"  Mean time: {np.mean(times):.2f} ms")
        print(f"  Std time: {np.std(times):.2f} ms")
    
    print("\n✓ Model verification complete!")


def export_all(
    model_path: str,
    output_dir: str,
    config_path: Optional[str] = None,
    test_image_path: Optional[str] = None
):
    """
    Export model to all deployment formats.
    
    Args:
        model_path: Path to trained model (.pt)
        output_dir: Output directory for exported models
        config_path: Path to config file
        test_image_path: Path to test image for verification
    """
    print(f"\n{'='*60}")
    print("Corn Kernel Detection - Model Export")
    print(f"{'='*60}")
    
    # Load config
    if config_path:
        config = load_config(config_path)
        input_size = config['model']['input_size']
        export_config = config.get('export', {})
    else:
        input_size = 416
        export_config = {}
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    model_name = Path(model_path).stem
    
    # Export to ONNX
    print("\n[1/3] Exporting to ONNX...")
    onnx_path = export_to_onnx(
        model_path=model_path,
        output_path=str(output_dir / f"{model_name}.onnx"),
        input_size=input_size,
        opset=export_config.get('onnx', {}).get('opset', 13),
        simplify=export_config.get('onnx', {}).get('simplify', True)
    )
    
    # Quantize ONNX to INT8
    print("\n[2/3] Quantizing ONNX to INT8...")
    onnx_int8_path = quantize_onnx_int8(
        onnx_path=onnx_path,
        output_path=str(output_dir / f"{model_name}_int8.onnx")
    )
    
    # Export to TFLite
    print("\n[3/3] Exporting to TFLite...")
    tflite_path = export_to_tflite(
        model_path=model_path,
        output_path=str(output_dir / f"{model_name}_int8.tflite"),
        input_size=input_size,
        quantization=export_config.get('tflite', {}).get('quantization', 'int8')
    )
    
    # Verify models
    print("\n" + "="*60)
    print("Verifying Exported Models")
    print("="*60)
    
    if os.path.exists(onnx_path):
        verify_exported_model(onnx_path, test_image_path, input_size)
    
    if os.path.exists(onnx_int8_path):
        verify_exported_model(onnx_int8_path, test_image_path, input_size)
    
    # Summary
    print("\n" + "="*60)
    print("Export Summary")
    print("="*60)
    print(f"Output directory: {output_dir}")
    print("\nExported models:")
    for f in output_dir.glob('*'):
        if f.is_file():
            size_mb = f.stat().st_size / 1024 / 1024
            print(f"  {f.name}: {size_mb:.2f} MB")
    
    print("\nRecommended for Raspberry Pi 4:")
    print(f"  1. {model_name}_int8.onnx (ONNX Runtime)")
    print(f"  2. {model_name}_int8.tflite (TFLite)")
    print("\nUsage example:")
    print(f"  python src/inference.py --model {output_dir}/{model_name}_int8.onnx --source image.jpg")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Export Corn Kernel Detection Model')
    
    parser.add_argument('--model', type=str, required=True, help='Path to trained model (.pt)')
    parser.add_argument('--output', type=str, default='./exports', help='Output directory')
    parser.add_argument('--config', type=str, default=None, help='Path to config file')
    parser.add_argument('--format', type=str, default='all', 
                       choices=['all', 'onnx', 'tflite', 'ncnn'],
                       help='Export format')
    parser.add_argument('--quantization', type=str, default='int8',
                       choices=['fp32', 'fp16', 'int8'],
                       help='Quantization type for TFLite')
    parser.add_argument('--input-size', type=int, default=416, help='Model input size')
    parser.add_argument('--test-image', type=str, default=None, help='Test image for verification')
    
    args = parser.parse_args()
    
    if args.format == 'all':
        export_all(
            model_path=args.model,
            output_dir=args.output,
            config_path=args.config,
            test_image_path=args.test_image
        )
    elif args.format == 'onnx':
        export_to_onnx(
            model_path=args.model,
            input_size=args.input_size
        )
    elif args.format == 'tflite':
        export_to_tflite(
            model_path=args.model,
            input_size=args.input_size,
            quantization=args.quantization
        )
    elif args.format == 'ncnn':
        export_to_ncnn(
            model_path=args.model,
            input_size=args.input_size
        )


if __name__ == "__main__":
    main()
