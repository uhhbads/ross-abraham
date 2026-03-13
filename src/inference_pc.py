"""
Inference Script for Standard PC/Server Environment
Corn Kernel Aflatoxin Detection using YOLOv8

This script is optimized for desktop/server environments with:
- Full GPU acceleration support
- PyTorch and ONNX backends
- High-resolution processing
- Batch processing capabilities
"""

import cv2
import numpy as np
import torch
import time
import yaml
import argparse
from pathlib import Path
from typing import List, Tuple, Optional, Union
from dataclasses import dataclass

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False


@dataclass
class Detection:
    """Single detection result."""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str


class CornKernelDetectorPC:
    """
    Corn kernel detector optimized for PC/Server environments.
    
    Supports:
    - PyTorch (.pt) models with GPU acceleration
    - ONNX models with CUDA/CPU execution
    - Batch processing for high throughput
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
        iou_threshold: float = 0.45
    ):
        """
        Initialize the detector.
        
        Args:
            model_path: Path to model file (.pt or .onnx)
            config_path: Optional path to config.yaml
            device: Device to run inference ('auto', 'cuda', 'cpu')
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
        """
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # Load config if provided
        if config_path:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            self.conf_threshold = config['model'].get('conf_threshold', conf_threshold)
            self.iou_threshold = config['model'].get('iou_threshold', iou_threshold)
            self.input_size = config['model'].get('input_size', 416)
        else:
            self.input_size = 416
        
        # Determine device
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        # Load model based on extension
        self.backend = self._load_model()
        
        print(f"✅ Model loaded: {self.model_path.name}")
        print(f"   Backend: {self.backend}")
        print(f"   Device: {self.device}")
        print(f"   Input size: {self.input_size}x{self.input_size}")
    
    def _load_model(self) -> str:
        """Load model based on file extension."""
        suffix = self.model_path.suffix.lower()
        
        if suffix == '.pt':
            if not ULTRALYTICS_AVAILABLE:
                raise ImportError("ultralytics not installed. Run: pip install ultralytics")
            self.model = YOLO(str(self.model_path))
            self.model.to(self.device)
            return 'pytorch'
        
        elif suffix == '.onnx':
            if not ONNX_AVAILABLE:
                raise ImportError("onnxruntime not installed. Run: pip install onnxruntime-gpu")
            
            # Choose execution provider
            if self.device == 'cuda':
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            else:
                providers = ['CPUExecutionProvider']
            
            self.model = ort.InferenceSession(str(self.model_path), providers=providers)
            self.input_name = self.model.get_inputs()[0].name
            self.output_names = [o.name for o in self.model.get_outputs()]
            return 'onnx'
        
        else:
            raise ValueError(f"Unsupported model format: {suffix}")
    
    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        Preprocess image for inference.
        
        Args:
            image: BGR image from cv2.imread()
            
        Returns:
            Preprocessed image tensor, scale factor, original size
        """
        orig_h, orig_w = image.shape[:2]
        
        # Resize with aspect ratio preservation
        scale = min(self.input_size / orig_w, self.input_size / orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        resized = cv2.resize(image, (new_w, new_h))
        
        # Pad to square
        padded = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized
        
        # Convert to RGB and normalize
        img_rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        img_normalized = img_rgb.astype(np.float32) / 255.0
        
        # Transpose to CHW format and add batch dimension
        img_tensor = np.transpose(img_normalized, (2, 0, 1))[np.newaxis, ...]
        
        return img_tensor, scale, (orig_w, orig_h)
    
    def postprocess(
        self,
        outputs: np.ndarray,
        scale: float,
        orig_size: Tuple[int, int]
    ) -> List[Detection]:
        """
        Postprocess model outputs to get detections.
        
        Args:
            outputs: Raw model outputs
            scale: Scale factor used in preprocessing
            orig_size: Original image size (w, h)
            
        Returns:
            List of Detection objects
        """
        detections = []
        
        # Handle different output formats
        if len(outputs.shape) == 3:
            outputs = outputs[0]  # Remove batch dimension
        
        if outputs.shape[0] < outputs.shape[1]:
            outputs = outputs.T  # Transpose if needed
        
        orig_w, orig_h = orig_size
        
        for row in outputs:
            if len(row) >= 7:  # x, y, w, h, conf, class_scores...
                x, y, w, h = row[:4]
                class_scores = row[4:]
                
                # Get class with highest score
                class_id = np.argmax(class_scores)
                confidence = class_scores[class_id]
                
                if confidence < self.conf_threshold:
                    continue
                
                # Convert to corner format and scale back
                x1 = int((x - w/2) / scale)
                y1 = int((y - h/2) / scale)
                x2 = int((x + w/2) / scale)
                y2 = int((y + h/2) / scale)
                
                # Clip to image bounds
                x1 = max(0, min(x1, orig_w))
                y1 = max(0, min(y1, orig_h))
                x2 = max(0, min(x2, orig_w))
                y2 = max(0, min(y2, orig_h))
                
                detections.append(Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(confidence),
                    class_id=int(class_id),
                    class_name=self.CLASS_NAMES[int(class_id)]
                ))
        
        # Apply NMS
        if detections:
            detections = self._nms(detections)
        
        return detections
    
    def _nms(self, detections: List[Detection]) -> List[Detection]:
        """Apply Non-Maximum Suppression."""
        if not detections:
            return []
        
        boxes = np.array([d.bbox for d in detections])
        scores = np.array([d.confidence for d in detections])
        
        # Calculate IoU and suppress overlapping boxes
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        
        indices = np.argsort(scores)[::-1]
        keep = []
        
        while len(indices) > 0:
            i = indices[0]
            keep.append(i)
            
            if len(indices) == 1:
                break
            
            # Calculate IoU with remaining boxes
            xx1 = np.maximum(x1[i], x1[indices[1:]])
            yy1 = np.maximum(y1[i], y1[indices[1:]])
            xx2 = np.minimum(x2[i], x2[indices[1:]])
            yy2 = np.minimum(y2[i], y2[indices[1:]])
            
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            union = areas[i] + areas[indices[1:]] - inter
            iou = inter / (union + 1e-6)
            
            # Keep boxes with IoU below threshold
            indices = indices[1:][iou < self.iou_threshold]
        
        return [detections[i] for i in keep]
    
    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        Run detection on a single image.
        
        Args:
            image: BGR image from cv2.imread()
            
        Returns:
            List of Detection objects
        """
        if self.backend == 'pytorch':
            return self._detect_pytorch(image)
        elif self.backend == 'onnx':
            return self._detect_onnx(image)
    
    def _detect_pytorch(self, image: np.ndarray) -> List[Detection]:
        """Run inference using PyTorch backend."""
        results = self.model.predict(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.input_size,
            verbose=False
        )[0]
        
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            
            detections.append(Detection(
                bbox=(int(x1), int(y1), int(x2), int(y2)),
                confidence=conf,
                class_id=cls_id,
                class_name=self.CLASS_NAMES[cls_id]
            ))
        
        return detections
    
    def _detect_onnx(self, image: np.ndarray) -> List[Detection]:
        """Run inference using ONNX backend."""
        img_tensor, scale, orig_size = self.preprocess(image)
        
        outputs = self.model.run(self.output_names, {self.input_name: img_tensor})
        
        return self.postprocess(outputs[0], scale, orig_size)
    
    def detect_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        """
        Run detection on a batch of images.
        
        Args:
            images: List of BGR images
            
        Returns:
            List of detection lists, one per image
        """
        return [self.detect(img) for img in images]
    
    def draw_detections(
        self,
        image: np.ndarray,
        detections: List[Detection],
        show_confidence: bool = True
    ) -> np.ndarray:
        """
        Draw detection boxes on image.
        
        Args:
            image: BGR image
            detections: List of Detection objects
            show_confidence: Whether to show confidence scores
            
        Returns:
            Annotated image
        """
        annotated = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = self.CLASS_COLORS[det.class_name]
            
            # Draw box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            if show_confidence:
                label = f"{det.class_name}: {det.confidence:.2f}"
            else:
                label = det.class_name
            
            # Calculate label size and position
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            
            # Draw label background
            cv2.rectangle(
                annotated,
                (x1, y1 - label_h - baseline - 5),
                (x1 + label_w, y1),
                color, -1
            )
            
            # Draw label text
            cv2.putText(
                annotated, label,
                (x1, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
            )
        
        return annotated
    
    def get_summary(self, detections: List[Detection]) -> dict:
        """
        Get summary statistics of detections.
        
        Args:
            detections: List of Detection objects
            
        Returns:
            Dictionary with counts per class
        """
        summary = {name: 0 for name in self.CLASS_NAMES}
        for det in detections:
            summary[det.class_name] += 1
        
        summary['total'] = len(detections)
        summary['contamination_rate'] = (
            (summary['aflatoxin'] + summary['non_aflatoxin_disease']) / 
            max(1, summary['total'])
        )
        
        return summary


def process_image(
    detector: CornKernelDetectorPC,
    image_path: str,
    output_path: Optional[str] = None,
    show: bool = False
) -> Tuple[List[Detection], dict]:
    """
    Process a single image.
    
    Args:
        detector: CornKernelDetectorPC instance
        image_path: Path to input image
        output_path: Optional path to save annotated image
        show: Whether to display the image
        
    Returns:
        Tuple of (detections, summary)
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Run detection
    start_time = time.perf_counter()
    detections = detector.detect(image)
    inference_time = (time.perf_counter() - start_time) * 1000
    
    # Get summary
    summary = detector.get_summary(detections)
    summary['inference_time_ms'] = inference_time
    
    # Draw and optionally save/show
    annotated = detector.draw_detections(image, detections)
    
    if output_path:
        cv2.imwrite(output_path, annotated)
        print(f"Saved: {output_path}")
    
    if show:
        cv2.imshow('Detections', annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return detections, summary


def process_video(
    detector: CornKernelDetectorPC,
    video_path: str,
    output_path: Optional[str] = None,
    show: bool = False
) -> dict:
    """
    Process a video file.
    
    Args:
        detector: CornKernelDetectorPC instance
        video_path: Path to input video
        output_path: Optional path to save annotated video
        show: Whether to display while processing
        
    Returns:
        Dictionary with statistics
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Setup video writer
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    total_time = 0
    all_summaries = []
    
    print(f"Processing video: {video_path}")
    print(f"Total frames: {total_frames}")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run detection
        start_time = time.perf_counter()
        detections = detector.detect(frame)
        inference_time = time.perf_counter() - start_time
        total_time += inference_time
        
        # Get summary
        summary = detector.get_summary(detections)
        all_summaries.append(summary)
        
        # Draw detections
        annotated = detector.draw_detections(frame, detections)
        
        # Add FPS counter
        current_fps = 1.0 / inference_time if inference_time > 0 else 0
        cv2.putText(
            annotated, f"FPS: {current_fps:.1f}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
        )
        
        if writer:
            writer.write(annotated)
        
        if show:
            cv2.imshow('Video Detection', annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        frame_count += 1
        if frame_count % 100 == 0:
            print(f"Processed {frame_count}/{total_frames} frames")
    
    cap.release()
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    
    # Calculate statistics
    avg_fps = frame_count / total_time if total_time > 0 else 0
    
    stats = {
        'total_frames': frame_count,
        'avg_fps': avg_fps,
        'avg_inference_ms': (total_time / frame_count) * 1000 if frame_count > 0 else 0,
        'total_detections': sum(s['total'] for s in all_summaries),
        'avg_detections_per_frame': sum(s['total'] for s in all_summaries) / max(1, frame_count)
    }
    
    print(f"\n✅ Video processing complete!")
    print(f"   Avg FPS: {stats['avg_fps']:.1f}")
    print(f"   Total detections: {stats['total_detections']}")
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description='Corn Kernel Aflatoxin Detection - PC Inference'
    )
    parser.add_argument(
        '--model', '-m',
        required=True,
        help='Path to model file (.pt or .onnx)'
    )
    parser.add_argument(
        '--source', '-s',
        required=True,
        help='Path to image, video, or directory'
    )
    parser.add_argument(
        '--output', '-o',
        default=None,
        help='Output path for annotated results'
    )
    parser.add_argument(
        '--config', '-c',
        default=None,
        help='Path to config.yaml'
    )
    parser.add_argument(
        '--device',
        default='auto',
        choices=['auto', 'cuda', 'cpu'],
        help='Device for inference'
    )
    parser.add_argument(
        '--conf',
        type=float,
        default=0.25,
        help='Confidence threshold'
    )
    parser.add_argument(
        '--iou',
        type=float,
        default=0.45,
        help='IoU threshold for NMS'
    )
    parser.add_argument(
        '--show',
        action='store_true',
        help='Display results'
    )
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = CornKernelDetectorPC(
        model_path=args.model,
        config_path=args.config,
        device=args.device,
        conf_threshold=args.conf,
        iou_threshold=args.iou
    )
    
    source_path = Path(args.source)
    
    # Process based on source type
    if source_path.is_file():
        if source_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
            # Single image
            output = args.output or str(source_path.parent / f"{source_path.stem}_detected{source_path.suffix}")
            detections, summary = process_image(
                detector, str(source_path), output, args.show
            )
            print(f"\n📊 Results:")
            print(f"   Total kernels: {summary['total']}")
            print(f"   Aflatoxin: {summary['aflatoxin']}")
            print(f"   Healthy: {summary['healthy']}")
            print(f"   Non-aflatoxin disease: {summary['non_aflatoxin_disease']}")
            print(f"   Contamination rate: {summary['contamination_rate']*100:.1f}%")
            print(f"   Inference time: {summary['inference_time_ms']:.1f}ms")
            
        elif source_path.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
            # Video
            output = args.output or str(source_path.parent / f"{source_path.stem}_detected.mp4")
            stats = process_video(detector, str(source_path), output, args.show)
            
    elif source_path.is_dir():
        # Directory of images
        image_files = list(source_path.glob('*.jpg')) + list(source_path.glob('*.png'))
        
        output_dir = Path(args.output) if args.output else source_path / 'detected'
        output_dir.mkdir(exist_ok=True)
        
        print(f"Processing {len(image_files)} images...")
        
        all_summaries = []
        for img_path in image_files:
            output_path = output_dir / f"{img_path.stem}_detected{img_path.suffix}"
            _, summary = process_image(detector, str(img_path), str(output_path))
            all_summaries.append(summary)
        
        # Aggregate stats
        total_kernels = sum(s['total'] for s in all_summaries)
        total_aflatoxin = sum(s['aflatoxin'] for s in all_summaries)
        total_healthy = sum(s['healthy'] for s in all_summaries)
        total_disease = sum(s['non_aflatoxin_disease'] for s in all_summaries)
        
        print(f"\n📊 Batch Results ({len(image_files)} images):")
        print(f"   Total kernels: {total_kernels}")
        print(f"   Aflatoxin: {total_aflatoxin}")
        print(f"   Healthy: {total_healthy}")
        print(f"   Non-aflatoxin disease: {total_disease}")
        print(f"   Overall contamination: {(total_aflatoxin + total_disease) / max(1, total_kernels) * 100:.1f}%")
    
    else:
        print(f"❌ Source not found: {source_path}")


if __name__ == '__main__':
    main()
