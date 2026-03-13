"""
Corn Kernel Aflatoxin Detection - Inference Module
Optimized for Raspberry Pi 4 deployment with TFLite/ONNX support.
"""

import os
import sys
import cv2
import time
import yaml
import numpy as np
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Union
from dataclasses import dataclass


@dataclass
class Detection:
    """Detection result for a single object."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    
    def to_dict(self) -> dict:
        return {
            'class_id': self.class_id,
            'class_name': self.class_name,
            'confidence': self.confidence,
            'bbox': list(self.bbox)
        }


class CornKernelDetector:
    """
    Base detector class for corn kernel aflatoxin detection.
    Supports multiple inference backends for flexible deployment.
    """
    
    CLASS_NAMES = ['aflatoxin', 'healthy', 'non_aflatoxin_disease']
    CLASS_COLORS = [
        (255, 0, 0),    # Red - aflatoxin (dangerous)
        (0, 255, 0),    # Green - healthy
        (255, 165, 0)   # Orange - non-aflatoxin disease
    ]
    
    def __init__(
        self,
        model_path: str,
        input_size: int = 416,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        num_threads: int = 4
    ):
        """
        Initialize detector.
        
        Args:
            model_path: Path to model file (.pt, .onnx, or .tflite)
            input_size: Model input size (square)
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            num_threads: Number of threads for inference (CPU)
        """
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.num_threads = num_threads
        
        # Determine backend from file extension
        self.backend = self._detect_backend()
        
        # Load model
        self.model = self._load_model()
        
        print(f"Loaded {self.backend} model from {model_path}")
        print(f"Input size: {input_size}x{input_size}")
        print(f"Confidence threshold: {conf_threshold}")
    
    def _detect_backend(self) -> str:
        """Detect inference backend from model file extension."""
        suffix = self.model_path.suffix.lower()
        
        if suffix == '.pt':
            return 'pytorch'
        elif suffix == '.onnx':
            return 'onnx'
        elif suffix == '.tflite':
            return 'tflite'
        else:
            raise ValueError(f"Unsupported model format: {suffix}")
    
    def _load_model(self):
        """Load model based on backend."""
        if self.backend == 'pytorch':
            return self._load_pytorch_model()
        elif self.backend == 'onnx':
            return self._load_onnx_model()
        elif self.backend == 'tflite':
            return self._load_tflite_model()
    
    def _load_pytorch_model(self):
        """Load PyTorch/Ultralytics model."""
        from ultralytics import YOLO
        return YOLO(str(self.model_path))
    
    def _load_onnx_model(self):
        """Load ONNX model."""
        import onnxruntime as ort
        
        # Session options for optimization
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = self.num_threads
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        # Use CPU execution provider (for RPi4 compatibility)
        providers = ['CPUExecutionProvider']
        
        session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=providers
        )
        
        return session
    
    def _load_tflite_model(self):
        """Load TensorFlow Lite model."""
        try:
            import tflite_runtime.interpreter as tflite
        except ImportError:
            import tensorflow as tf
            tflite = tf.lite
        
        interpreter = tflite.Interpreter(
            model_path=str(self.model_path),
            num_threads=self.num_threads
        )
        interpreter.allocate_tensors()
        
        return interpreter
    
    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int], Tuple[float, float]]:
        """
        Preprocess image for inference.
        
        Args:
            image: Input image (BGR format from cv2)
            
        Returns:
            preprocessed: Preprocessed image tensor
            original_shape: Original image shape (h, w)
            scale: Scale factors (scale_x, scale_y)
        """
        original_shape = image.shape[:2]  # (h, w)
        
        # Resize with letterbox (maintain aspect ratio)
        h, w = original_shape
        scale = min(self.input_size / h, self.input_size / w)
        new_w, new_h = int(w * scale), int(h * scale)
        
        resized = cv2.resize(image, (new_w, new_h))
        
        # Create letterbox image
        letterbox = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        pad_x = (self.input_size - new_w) // 2
        pad_y = (self.input_size - new_h) // 2
        letterbox[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized
        
        # Convert BGR to RGB
        letterbox = cv2.cvtColor(letterbox, cv2.COLOR_BGR2RGB)
        
        # Normalize and transpose
        preprocessed = letterbox.astype(np.float32) / 255.0
        preprocessed = preprocessed.transpose(2, 0, 1)  # HWC to CHW
        preprocessed = np.expand_dims(preprocessed, axis=0)  # Add batch dim
        
        scale_factors = (scale, scale)
        pad = (pad_x, pad_y)
        
        return preprocessed, original_shape, scale_factors, pad
    
    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        Run detection on image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            List of Detection objects
        """
        if self.backend == 'pytorch':
            return self._detect_pytorch(image)
        elif self.backend == 'onnx':
            return self._detect_onnx(image)
        elif self.backend == 'tflite':
            return self._detect_tflite(image)
    
    def _detect_pytorch(self, image: np.ndarray) -> List[Detection]:
        """Run detection using PyTorch/Ultralytics."""
        results = self.model(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False
        )[0]
        
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0].cpu().numpy())
            class_id = int(box.cls[0].cpu().numpy())
            
            detections.append(Detection(
                class_id=class_id,
                class_name=self.CLASS_NAMES[class_id],
                confidence=conf,
                bbox=(x1, y1, x2, y2)
            ))
        
        return detections
    
    def _detect_onnx(self, image: np.ndarray) -> List[Detection]:
        """Run detection using ONNX Runtime."""
        # Preprocess
        preprocessed, original_shape, scale, pad = self.preprocess(image)
        
        # Get input name
        input_name = self.model.get_inputs()[0].name
        
        # Run inference
        outputs = self.model.run(None, {input_name: preprocessed})
        
        # Post-process
        detections = self._postprocess_yolo(
            outputs[0], original_shape, scale, pad
        )
        
        return detections
    
    def _detect_tflite(self, image: np.ndarray) -> List[Detection]:
        """Run detection using TensorFlow Lite."""
        # Preprocess
        preprocessed, original_shape, scale, pad = self.preprocess(image)
        
        # Get input/output details
        input_details = self.model.get_input_details()
        output_details = self.model.get_output_details()
        
        # Check if model expects INT8 input
        input_dtype = input_details[0]['dtype']
        if input_dtype == np.uint8:
            # Quantized model
            input_scale, input_zero_point = input_details[0]['quantization']
            preprocessed = (preprocessed / input_scale + input_zero_point).astype(np.uint8)
        
        # Set input tensor
        self.model.set_tensor(input_details[0]['index'], preprocessed)
        
        # Run inference
        self.model.invoke()
        
        # Get output
        output = self.model.get_tensor(output_details[0]['index'])
        
        # Dequantize if needed
        output_dtype = output_details[0]['dtype']
        if output_dtype == np.uint8:
            output_scale, output_zero_point = output_details[0]['quantization']
            output = (output.astype(np.float32) - output_zero_point) * output_scale
        
        # Post-process
        detections = self._postprocess_yolo(
            output, original_shape, scale, pad
        )
        
        return detections
    
    def _postprocess_yolo(
        self,
        output: np.ndarray,
        original_shape: Tuple[int, int],
        scale: Tuple[float, float],
        pad: Tuple[int, int]
    ) -> List[Detection]:
        """
        Post-process YOLO output.
        
        Args:
            output: Raw model output [1, num_detections, 4+num_classes]
            original_shape: Original image shape (h, w)
            scale: Scale factors used in preprocessing
            pad: Padding used in preprocessing
            
        Returns:
            List of Detection objects
        """
        # Output format: [batch, num_boxes, 4 + num_classes]
        # where 4 = [x_center, y_center, width, height]
        
        output = output[0]  # Remove batch dimension
        
        # Transpose if needed (some models output [4+classes, num_boxes])
        if output.shape[0] < output.shape[1]:
            output = output.T
        
        boxes = output[:, :4]
        scores = output[:, 4:]
        
        # Get best class for each box
        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)
        
        # Filter by confidence
        mask = confidences > self.conf_threshold
        boxes = boxes[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]
        
        if len(boxes) == 0:
            return []
        
        # Convert to x1, y1, x2, y2 format
        boxes_xyxy = np.zeros_like(boxes)
        boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2  # x1
        boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2  # y1
        boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2  # x2
        boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2  # y2
        
        # Remove padding and scale to original image
        pad_x, pad_y = pad
        scale_x, scale_y = scale
        
        boxes_xyxy[:, 0] = (boxes_xyxy[:, 0] - pad_x) / scale_x
        boxes_xyxy[:, 1] = (boxes_xyxy[:, 1] - pad_y) / scale_y
        boxes_xyxy[:, 2] = (boxes_xyxy[:, 2] - pad_x) / scale_x
        boxes_xyxy[:, 3] = (boxes_xyxy[:, 3] - pad_y) / scale_y
        
        # Clip to image bounds
        h, w = original_shape
        boxes_xyxy[:, 0] = np.clip(boxes_xyxy[:, 0], 0, w)
        boxes_xyxy[:, 1] = np.clip(boxes_xyxy[:, 1], 0, h)
        boxes_xyxy[:, 2] = np.clip(boxes_xyxy[:, 2], 0, w)
        boxes_xyxy[:, 3] = np.clip(boxes_xyxy[:, 3], 0, h)
        
        # Apply NMS
        indices = self._nms(boxes_xyxy, confidences)
        
        # Create Detection objects
        detections = []
        for i in indices:
            x1, y1, x2, y2 = boxes_xyxy[i].astype(int)
            detections.append(Detection(
                class_id=int(class_ids[i]),
                class_name=self.CLASS_NAMES[class_ids[i]],
                confidence=float(confidences[i]),
                bbox=(x1, y1, x2, y2)
            ))
        
        return detections
    
    def _nms(
        self,
        boxes: np.ndarray,
        scores: np.ndarray
    ) -> List[int]:
        """
        Apply Non-Maximum Suppression.
        
        Args:
            boxes: Bounding boxes (N, 4) in x1y1x2y2 format
            scores: Confidence scores (N,)
            
        Returns:
            List of indices to keep
        """
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            if order.size == 1:
                break
            
            # Compute IoU with rest
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            
            intersection = w * h
            union = areas[i] + areas[order[1:]] - intersection
            iou = intersection / (union + 1e-6)
            
            # Keep boxes with IoU less than threshold
            inds = np.where(iou <= self.iou_threshold)[0]
            order = order[inds + 1]
        
        return keep
    
    def visualize(
        self,
        image: np.ndarray,
        detections: List[Detection],
        show_labels: bool = True,
        show_confidence: bool = True
    ) -> np.ndarray:
        """
        Draw detections on image.
        
        Args:
            image: Input image (BGR)
            detections: List of Detection objects
            show_labels: Whether to show class labels
            show_confidence: Whether to show confidence scores
            
        Returns:
            Annotated image
        """
        result = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = self.CLASS_COLORS[det.class_id]
            
            # Draw box
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            if show_labels:
                label = det.class_name
                if show_confidence:
                    label += f' {det.confidence:.2f}'
                
                # Background for text
                (label_w, label_h), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                cv2.rectangle(
                    result,
                    (x1, y1 - label_h - 10),
                    (x1 + label_w, y1),
                    color,
                    -1
                )
                cv2.putText(
                    result, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
                )
        
        return result
    
    def get_summary(self, detections: List[Detection]) -> Dict[str, int]:
        """
        Get detection summary by class.
        
        Args:
            detections: List of Detection objects
            
        Returns:
            Dictionary with count per class
        """
        summary = {name: 0 for name in self.CLASS_NAMES}
        for det in detections:
            summary[det.class_name] += 1
        return summary
    
    def benchmark(
        self,
        image: np.ndarray,
        num_iterations: int = 100,
        warmup: int = 10
    ) -> Dict[str, float]:
        """
        Benchmark inference speed.
        
        Args:
            image: Test image
            num_iterations: Number of iterations to run
            warmup: Number of warmup iterations
            
        Returns:
            Dictionary with timing statistics
        """
        # Warmup
        for _ in range(warmup):
            _ = self.detect(image)
        
        # Benchmark
        times = []
        for _ in range(num_iterations):
            start = time.perf_counter()
            _ = self.detect(image)
            end = time.perf_counter()
            times.append((end - start) * 1000)  # Convert to ms
        
        times = np.array(times)
        
        return {
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'min_ms': float(np.min(times)),
            'max_ms': float(np.max(times)),
            'fps': float(1000 / np.mean(times))
        }


def run_inference_on_image(
    model_path: str,
    image_path: str,
    output_path: Optional[str] = None,
    config_path: Optional[str] = None
):
    """
    Run inference on a single image.
    
    Args:
        model_path: Path to model file
        image_path: Path to input image
        output_path: Path to save annotated image (optional)
        config_path: Path to config file (optional)
    """
    # Load config if provided
    if config_path:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        input_size = config['model']['input_size']
        conf_threshold = config['model']['conf_threshold']
        iou_threshold = config['model']['iou_threshold']
    else:
        input_size = 416
        conf_threshold = 0.25
        iou_threshold = 0.45
    
    # Initialize detector
    detector = CornKernelDetector(
        model_path=model_path,
        input_size=input_size,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold
    )
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # Run detection
    start = time.perf_counter()
    detections = detector.detect(image)
    inference_time = (time.perf_counter() - start) * 1000
    
    # Print results
    print(f"\nImage: {image_path}")
    print(f"Inference time: {inference_time:.2f} ms")
    print(f"Detections: {len(detections)}")
    
    summary = detector.get_summary(detections)
    print("\nDetection Summary:")
    for class_name, count in summary.items():
        print(f"  {class_name}: {count}")
    
    # Visualize
    result = detector.visualize(image, detections)
    
    # Save or display
    if output_path:
        cv2.imwrite(output_path, result)
        print(f"\nSaved to: {output_path}")
    else:
        cv2.imshow('Corn Kernel Detection', result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_inference_on_video(
    model_path: str,
    video_source: Union[str, int] = 0,
    output_path: Optional[str] = None,
    config_path: Optional[str] = None
):
    """
    Run inference on video or camera stream.
    
    Args:
        model_path: Path to model file
        video_source: Video file path or camera index (0 for default camera)
        output_path: Path to save output video (optional)
        config_path: Path to config file (optional)
    """
    # Load config
    if config_path:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        input_size = config['model']['input_size']
        conf_threshold = config['model']['conf_threshold']
        iou_threshold = config['model']['iou_threshold']
    else:
        input_size = 416
        conf_threshold = 0.25
        iou_threshold = 0.45
    
    # Initialize detector
    detector = CornKernelDetector(
        model_path=model_path,
        input_size=input_size,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold
    )
    
    # Open video
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video source: {video_source}")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Setup video writer if output path specified
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"\nProcessing video: {video_source}")
    print(f"Resolution: {width}x{height} @ {fps} FPS")
    print("Press 'q' to quit\n")
    
    frame_count = 0
    total_time = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run detection
        start = time.perf_counter()
        detections = detector.detect(frame)
        inference_time = (time.perf_counter() - start) * 1000
        total_time += inference_time
        frame_count += 1
        
        # Visualize
        result = detector.visualize(frame, detections)
        
        # Add FPS counter
        current_fps = 1000 / inference_time if inference_time > 0 else 0
        cv2.putText(
            result, f'FPS: {current_fps:.1f}', (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
        )
        
        # Write output
        if writer:
            writer.write(result)
        
        # Display
        cv2.imshow('Corn Kernel Detection', result)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    
    # Print summary
    avg_time = total_time / frame_count if frame_count > 0 else 0
    avg_fps = 1000 / avg_time if avg_time > 0 else 0
    print(f"\nProcessed {frame_count} frames")
    print(f"Average inference time: {avg_time:.2f} ms")
    print(f"Average FPS: {avg_fps:.1f}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Corn Kernel Aflatoxin Detection - Inference')
    
    parser.add_argument('--model', type=str, required=True, help='Path to model file')
    parser.add_argument('--source', type=str, default='0', help='Image path, video path, or camera index')
    parser.add_argument('--output', type=str, default=None, help='Output path for results')
    parser.add_argument('--config', type=str, default=None, help='Path to config file')
    parser.add_argument('--benchmark', action='store_true', help='Run benchmark')
    
    args = parser.parse_args()
    
    # Determine source type
    source = args.source
    if source.isdigit():
        # Camera
        run_inference_on_video(
            model_path=args.model,
            video_source=int(source),
            output_path=args.output,
            config_path=args.config
        )
    elif source.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        # Video file
        run_inference_on_video(
            model_path=args.model,
            video_source=source,
            output_path=args.output,
            config_path=args.config
        )
    else:
        # Image file
        if args.benchmark:
            # Load config
            input_size = 416
            if args.config:
                with open(args.config, 'r') as f:
                    config = yaml.safe_load(f)
                input_size = config['model']['input_size']
            
            detector = CornKernelDetector(
                model_path=args.model,
                input_size=input_size
            )
            image = cv2.imread(source)
            results = detector.benchmark(image)
            
            print("\nBenchmark Results:")
            print(f"  Mean: {results['mean_ms']:.2f} ms")
            print(f"  Std: {results['std_ms']:.2f} ms")
            print(f"  Min: {results['min_ms']:.2f} ms")
            print(f"  Max: {results['max_ms']:.2f} ms")
            print(f"  FPS: {results['fps']:.1f}")
        else:
            run_inference_on_image(
                model_path=args.model,
                image_path=source,
                output_path=args.output,
                config_path=args.config
            )


if __name__ == "__main__":
    main()
