"""
Inference Script for Standard PC/Server Environment
EfficientDet-Lite Corn Kernel Aflatoxin Detection

Supports:
- PyTorch (.pt/.pth) models with GPU acceleration
- ONNX models with CUDA/CPU
- TensorFlow SavedModel
"""

import cv2
import numpy as np
import torch
import time
import yaml
import argparse
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass

# TensorFlow for EfficientDet
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# ONNX Runtime
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

# PyTorch EfficientDet
try:
    from effdet import create_model
    from effdet.bench import DetBenchPredict
    EFFDET_AVAILABLE = True
except ImportError:
    EFFDET_AVAILABLE = False


@dataclass
class Detection:
    """Single detection result."""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str


class EfficientDetDetectorPC:
    """
    EfficientDet-Lite detector for PC/Server environments.
    
    Supports:
    - PyTorch (.pt) with GPU acceleration
    - ONNX with CUDA/CPU
    - TensorFlow SavedModel
    """
    
    CLASS_NAMES = ['aflatoxin', 'healthy', 'non_aflatoxin_disease']
    CLASS_COLORS = {
        'aflatoxin': (0, 0, 255),        # Red - dangerous
        'healthy': (0, 255, 0),           # Green - safe
        'non_aflatoxin_disease': (255, 165, 0)  # Orange - warning
    }
    
    def __init__(
        self,
        model_path: str,
        config_path: Optional[str] = None,
        device: str = 'auto',
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        input_size: int = 320,
    ):
        """
        Initialize detector.
        
        Args:
            model_path: Path to model (.pt, .onnx, or SavedModel dir)
            config_path: Optional config.yaml path
            device: 'auto', 'cuda', or 'cpu'
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold for NMS
            input_size: Model input size
        """
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        
        # Load config
        if config_path:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            self.conf_threshold = config['model'].get('conf_threshold', conf_threshold)
            self.iou_threshold = config['model'].get('iou_threshold', iou_threshold)
            self.input_size = config['model'].get('input_size', input_size)
        
        # Determine device
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        # Load model
        self.backend = self._load_model()
        
        print(f"✅ EfficientDet-Lite loaded: {self.model_path.name}")
        print(f"   Backend: {self.backend}")
        print(f"   Device: {self.device}")
        print(f"   Input: {self.input_size}x{self.input_size}")
    
    def _load_model(self) -> str:
        """Load model based on format."""
        suffix = self.model_path.suffix.lower()
        
        if suffix in ['.pt', '.pth']:
            return self._load_pytorch()
        elif suffix == '.onnx':
            return self._load_onnx()
        elif self.model_path.is_dir():
            return self._load_tensorflow()
        else:
            raise ValueError(f"Unsupported model format: {suffix}")
    
    def _load_pytorch(self) -> str:
        """Load PyTorch EfficientDet model."""
        if not EFFDET_AVAILABLE:
            raise ImportError("effdet not installed. Run: pip install effdet")
        
        # Load checkpoint
        checkpoint = torch.load(str(self.model_path), map_location=self.device)
        config = checkpoint.get('config', {})
        
        # Create model
        arch = config.get('model', {}).get('architecture', 'efficientdet-lite0')
        num_classes = config.get('dataset', {}).get('num_classes', 3)
        
        model_name_map = {
            'efficientdet-lite0': 'tf_efficientdet_lite0',
            'efficientdet-lite1': 'tf_efficientdet_lite1',
            'efficientdet-lite2': 'tf_efficientdet_lite2',
        }
        model_name = model_name_map.get(arch, 'tf_efficientdet_lite0')
        
        self.model = create_model(
            model_name,
            bench_task='predict',
            num_classes=num_classes,
            pretrained=False,
            image_size=[self.input_size, self.input_size],
        )
        
        # Load weights
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        return 'pytorch'
    
    def _load_onnx(self) -> str:
        """Load ONNX model."""
        if not ONNX_AVAILABLE:
            raise ImportError("onnxruntime not installed")
        
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if self.device == 'cuda' else ['CPUExecutionProvider']
        self.model = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_name = self.model.get_inputs()[0].name
        self.output_names = [o.name for o in self.model.get_outputs()]
        
        return 'onnx'
    
    def _load_tensorflow(self) -> str:
        """Load TensorFlow SavedModel."""
        if not TF_AVAILABLE:
            raise ImportError("tensorflow not installed")
        
        self.model = tf.saved_model.load(str(self.model_path))
        self.infer = self.model.signatures['serving_default']
        
        return 'tensorflow'
    
    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Preprocess image.
        
        Args:
            image: BGR image
            
        Returns:
            Preprocessed tensor, metadata dict
        """
        orig_h, orig_w = image.shape[:2]
        
        # Resize
        resized = cv2.resize(image, (self.input_size, self.input_size))
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        normalized = rgb.astype(np.float32) / 255.0
        
        # Add batch dimension: (H, W, C) -> (1, H, W, C)
        batched = np.expand_dims(normalized, axis=0)
        
        # For PyTorch: (1, H, W, C) -> (1, C, H, W)
        if self.backend == 'pytorch':
            batched = np.transpose(batched, (0, 3, 1, 2))
        
        meta = {
            'orig_size': (orig_w, orig_h),
            'scale': (self.input_size / orig_w, self.input_size / orig_h),
        }
        
        return batched, meta
    
    def postprocess(self, outputs, meta: dict) -> List[Detection]:
        """
        Postprocess model outputs.
        
        Args:
            outputs: Raw model outputs
            meta: Preprocessing metadata
            
        Returns:
            List of Detection objects
        """
        detections = []
        orig_w, orig_h = meta['orig_size']
        scale_x, scale_y = meta['scale']
        
        # EfficientDet output format: [batch, num_detections, 6]
        # Each detection: [x1, y1, x2, y2, score, class_id]
        
        if isinstance(outputs, (list, tuple)):
            outputs = outputs[0]
        
        if isinstance(outputs, torch.Tensor):
            outputs = outputs.cpu().numpy()
        
        # Handle different output shapes
        if len(outputs.shape) == 3:
            outputs = outputs[0]  # Remove batch dim
        
        for det in outputs:
            if len(det) >= 6:
                x1, y1, x2, y2, score, class_id = det[:6]
            elif len(det) >= 5:
                x1, y1, x2, y2, score = det[:5]
                class_id = 0
            else:
                continue
            
            if score < self.conf_threshold:
                continue
            
            # Scale back to original image size
            x1 = int(x1 / scale_x)
            y1 = int(y1 / scale_y)
            x2 = int(x2 / scale_x)
            y2 = int(y2 / scale_y)
            
            # Clip to bounds
            x1 = max(0, min(x1, orig_w))
            y1 = max(0, min(y1, orig_h))
            x2 = max(0, min(x2, orig_w))
            y2 = max(0, min(y2, orig_h))
            
            class_id = int(class_id)
            if class_id >= len(self.CLASS_NAMES):
                class_id = 0
            
            detections.append(Detection(
                bbox=(x1, y1, x2, y2),
                confidence=float(score),
                class_id=class_id,
                class_name=self.CLASS_NAMES[class_id]
            ))
        
        # Apply NMS
        detections = self._nms(detections)
        
        return detections
    
    def _nms(self, detections: List[Detection]) -> List[Detection]:
        """Apply Non-Maximum Suppression."""
        if not detections:
            return []
        
        boxes = np.array([d.bbox for d in detections])
        scores = np.array([d.confidence for d in detections])
        
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        
        indices = np.argsort(scores)[::-1]
        keep = []
        
        while len(indices) > 0:
            i = indices[0]
            keep.append(i)
            
            if len(indices) == 1:
                break
            
            xx1 = np.maximum(x1[i], x1[indices[1:]])
            yy1 = np.maximum(y1[i], y1[indices[1:]])
            xx2 = np.minimum(x2[i], x2[indices[1:]])
            yy2 = np.minimum(y2[i], y2[indices[1:]])
            
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            union = areas[i] + areas[indices[1:]] - inter
            iou = inter / (union + 1e-6)
            
            indices = indices[1:][iou < self.iou_threshold]
        
        return [detections[i] for i in keep]
    
    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        Run detection on image.
        
        Args:
            image: BGR image
            
        Returns:
            List of Detection objects
        """
        input_tensor, meta = self.preprocess(image)
        
        if self.backend == 'pytorch':
            with torch.no_grad():
                tensor = torch.from_numpy(input_tensor).to(self.device)
                outputs = self.model(tensor)
        
        elif self.backend == 'onnx':
            outputs = self.model.run(self.output_names, {self.input_name: input_tensor})
        
        elif self.backend == 'tensorflow':
            tensor = tf.constant(input_tensor)
            outputs = self.infer(tensor)
            outputs = list(outputs.values())[0].numpy()
        
        return self.postprocess(outputs, meta)
    
    def draw_detections(
        self,
        image: np.ndarray,
        detections: List[Detection],
        show_confidence: bool = True
    ) -> np.ndarray:
        """Draw detection boxes on image."""
        annotated = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = self.CLASS_COLORS[det.class_name]
            
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            label = f"{det.class_name}: {det.confidence:.2f}" if show_confidence else det.class_name
            
            (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - lh - 5), (x1 + lw, y1), color, -1)
            cv2.putText(annotated, label, (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return annotated
    
    def get_summary(self, detections: List[Detection]) -> dict:
        """Get detection summary."""
        summary = {name: 0 for name in self.CLASS_NAMES}
        for det in detections:
            summary[det.class_name] += 1
        
        summary['total'] = len(detections)
        summary['contamination_rate'] = (
            (summary['aflatoxin'] + summary['non_aflatoxin_disease']) / 
            max(1, summary['total'])
        )
        return summary


def process_image(detector, image_path: str, output_path: Optional[str] = None, show: bool = False):
    """Process a single image."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load: {image_path}")
    
    start = time.perf_counter()
    detections = detector.detect(image)
    inference_ms = (time.perf_counter() - start) * 1000
    
    summary = detector.get_summary(detections)
    summary['inference_time_ms'] = inference_ms
    
    annotated = detector.draw_detections(image, detections)
    
    if output_path:
        cv2.imwrite(output_path, annotated)
        print(f"Saved: {output_path}")
    
    if show:
        cv2.imshow('Detections', annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return detections, summary


def process_video(detector, video_path: str, output_path: Optional[str] = None, show: bool = False):
    """Process video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    total_time = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        start = time.perf_counter()
        detections = detector.detect(frame)
        total_time += time.perf_counter() - start
        
        annotated = detector.draw_detections(frame, detections)
        
        current_fps = 1.0 / (total_time / (frame_count + 1))
        cv2.putText(annotated, f"FPS: {current_fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        if writer:
            writer.write(annotated)
        
        if show:
            cv2.imshow('Video', annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        frame_count += 1
    
    cap.release()
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    
    avg_fps = frame_count / total_time if total_time > 0 else 0
    print(f"Processed {frame_count} frames at {avg_fps:.1f} FPS")
    
    return {'frames': frame_count, 'avg_fps': avg_fps}


def main():
    parser = argparse.ArgumentParser(description='EfficientDet-Lite PC Inference')
    parser.add_argument('--model', '-m', required=True, help='Model path')
    parser.add_argument('--source', '-s', required=True, help='Image/video/directory')
    parser.add_argument('--output', '-o', default=None, help='Output path')
    parser.add_argument('--config', '-c', default=None, help='Config file')
    parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='IoU threshold')
    parser.add_argument('--input-size', type=int, default=320, help='Input size')
    parser.add_argument('--show', action='store_true', help='Display results')
    
    args = parser.parse_args()
    
    detector = EfficientDetDetectorPC(
        model_path=args.model,
        config_path=args.config,
        device=args.device,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        input_size=args.input_size,
    )
    
    source = Path(args.source)
    
    if source.is_file():
        if source.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
            output = args.output or str(source.parent / f"{source.stem}_detected{source.suffix}")
            detections, summary = process_image(detector, str(source), output, args.show)
            
            print(f"\n📊 Results:")
            print(f"   Total: {summary['total']}")
            print(f"   Aflatoxin: {summary['aflatoxin']}")
            print(f"   Healthy: {summary['healthy']}")
            print(f"   Disease: {summary['non_aflatoxin_disease']}")
            print(f"   Contamination: {summary['contamination_rate']*100:.1f}%")
            print(f"   Time: {summary['inference_time_ms']:.1f}ms")
        
        elif source.suffix.lower() in ['.mp4', '.avi', '.mov']:
            output = args.output or str(source.parent / f"{source.stem}_detected.mp4")
            process_video(detector, str(source), output, args.show)
    
    elif source.is_dir():
        images = list(source.glob('*.jpg')) + list(source.glob('*.png'))
        output_dir = Path(args.output) if args.output else source / 'detected'
        output_dir.mkdir(exist_ok=True)
        
        print(f"Processing {len(images)} images...")
        for img in images:
            out = output_dir / f"{img.stem}_detected{img.suffix}"
            process_image(detector, str(img), str(out))
        
        print(f"✅ Saved to {output_dir}")


if __name__ == '__main__':
    main()
