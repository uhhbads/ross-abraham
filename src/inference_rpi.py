"""
Inference Script Optimized for Raspberry Pi 4
Corn Kernel Aflatoxin Detection using TFLite

This script is optimized for Raspberry Pi 4 with:
- TFLite runtime with INT8 quantization
- CPU-only inference with multi-threading
- Memory-efficient processing
- Lightweight dependencies
"""

import cv2
import numpy as np
import time
import argparse
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass

try:
    import tflite_runtime.interpreter as tflite
    TFLITE_RUNTIME = True
except ImportError:
    try:
        import tensorflow.lite as tflite
        TFLITE_RUNTIME = False
    except ImportError:
        raise ImportError(
            "TFLite not available. Install with:\n"
            "  pip install tflite-runtime  (recommended for RPi)\n"
            "  or pip install tensorflow"
        )


@dataclass
class Detection:
    """Single detection result."""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str


class CornKernelDetectorRPi:
    """
    Corn kernel detector optimized for Raspberry Pi 4.
    
    Features:
    - TFLite with INT8 quantization for speed
    - Multi-threaded CPU inference
    - Memory-efficient image processing
    - Expected performance: 10-15 FPS on RPi 4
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
        num_threads: int = 4,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        input_size: int = 416
    ):
        """
        Initialize the RPi detector.
        
        Args:
            model_path: Path to TFLite model (.tflite)
            num_threads: Number of CPU threads (default: 4 for RPi 4)
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            input_size: Model input size (default: 416)
        """
        self.model_path = Path(model_path)
        self.num_threads = num_threads
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        
        # Load TFLite model
        self._load_model()
        
        print(f"✅ TFLite Model loaded: {self.model_path.name}")
        print(f"   Threads: {num_threads}")
        print(f"   Input: {self.input_size}x{self.input_size}")
        print(f"   Quantized: {self.is_quantized}")
    
    def _load_model(self):
        """Load TFLite model with optimal settings for RPi."""
        # Create interpreter
        self.interpreter = tflite.Interpreter(
            model_path=str(self.model_path),
            num_threads=self.num_threads
        )
        
        # Allocate tensors
        self.interpreter.allocate_tensors()
        
        # Get input/output details
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Get input shape and type
        self.input_shape = self.input_details[0]['shape']
        self.input_dtype = self.input_details[0]['dtype']
        
        # Check if quantized
        self.is_quantized = self.input_dtype == np.uint8 or self.input_dtype == np.int8
        
        # Get quantization parameters if quantized
        if self.is_quantized:
            self.input_scale = self.input_details[0].get('quantization_parameters', {}).get('scales', [1.0])[0]
            self.input_zero_point = self.input_details[0].get('quantization_parameters', {}).get('zero_points', [0])[0]
        
        # Update input size from model
        if len(self.input_shape) == 4:
            self.input_size = self.input_shape[2]  # Assume NHWC format
    
    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        Preprocess image for TFLite inference.
        
        Memory-efficient preprocessing optimized for RPi.
        
        Args:
            image: BGR image from cv2.imread()
            
        Returns:
            Preprocessed image tensor, scale factor, original size
        """
        orig_h, orig_w = image.shape[:2]
        
        # Calculate scale factor
        scale = min(self.input_size / orig_w, self.input_size / orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        
        # Resize image
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Create padded image (letterbox)
        if self.is_quantized:
            # Use 128 as neutral for int8/uint8
            padded = np.full((self.input_size, self.input_size, 3), 128, dtype=np.uint8)
        else:
            padded = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        
        padded[:new_h, :new_w] = resized
        
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        
        # Prepare tensor based on quantization
        if self.is_quantized:
            if self.input_dtype == np.int8:
                # INT8 quantization: subtract 128 from uint8
                img_tensor = img_rgb.astype(np.int8)
            else:
                # UINT8: use as is
                img_tensor = img_rgb
        else:
            # Float32: normalize to [0, 1]
            img_tensor = img_rgb.astype(np.float32) / 255.0
        
        # Add batch dimension
        img_tensor = np.expand_dims(img_tensor, axis=0)
        
        return img_tensor, scale, (orig_w, orig_h)
    
    def postprocess(
        self,
        outputs: np.ndarray,
        scale: float,
        orig_size: Tuple[int, int]
    ) -> List[Detection]:
        """
        Postprocess TFLite outputs to get detections.
        
        Args:
            outputs: Raw model outputs
            scale: Scale factor used in preprocessing
            orig_size: Original image size (w, h)
            
        Returns:
            List of Detection objects
        """
        detections = []
        orig_w, orig_h = orig_size
        
        # Handle different output formats
        if len(outputs.shape) == 3:
            outputs = outputs[0]  # Remove batch dimension
        
        # Transpose if needed (model might output [num_classes+4, num_boxes])
        if outputs.shape[0] < outputs.shape[1]:
            outputs = outputs.T
        
        for row in outputs:
            # YOLOv8 format: [x, y, w, h, class_scores...]
            if len(row) >= 4 + len(self.CLASS_NAMES):
                x, y, w, h = row[:4]
                class_scores = row[4:4+len(self.CLASS_NAMES)]
                
                # Get best class
                class_id = np.argmax(class_scores)
                confidence = float(class_scores[class_id])
                
                if confidence < self.conf_threshold:
                    continue
                
                # Convert center format to corner format
                x1 = (x - w/2) / scale
                y1 = (y - h/2) / scale
                x2 = (x + w/2) / scale
                y2 = (y + h/2) / scale
                
                # Clip to image bounds
                x1 = int(max(0, min(x1, orig_w)))
                y1 = int(max(0, min(y1, orig_h)))
                x2 = int(max(0, min(x2, orig_w)))
                y2 = int(max(0, min(y2, orig_h)))
                
                # Skip invalid boxes
                if x2 <= x1 or y2 <= y1:
                    continue
                
                detections.append(Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=confidence,
                    class_id=int(class_id),
                    class_name=self.CLASS_NAMES[int(class_id)]
                ))
        
        # Apply NMS
        if detections:
            detections = self._nms(detections)
        
        return detections
    
    def _nms(self, detections: List[Detection]) -> List[Detection]:
        """Apply Non-Maximum Suppression (efficient implementation for RPi)."""
        if not detections:
            return []
        
        # Extract boxes and scores
        boxes = np.array([d.bbox for d in detections], dtype=np.float32)
        scores = np.array([d.confidence for d in detections], dtype=np.float32)
        
        # Sort by confidence (descending)
        indices = np.argsort(scores)[::-1]
        
        keep = []
        while len(indices) > 0:
            i = indices[0]
            keep.append(i)
            
            if len(indices) == 1:
                break
            
            # Current box
            box_i = boxes[i]
            
            # Remaining boxes
            remaining = indices[1:]
            boxes_r = boxes[remaining]
            
            # Calculate IoU
            xx1 = np.maximum(box_i[0], boxes_r[:, 0])
            yy1 = np.maximum(box_i[1], boxes_r[:, 1])
            xx2 = np.minimum(box_i[2], boxes_r[:, 2])
            yy2 = np.minimum(box_i[3], boxes_r[:, 3])
            
            inter_w = np.maximum(0, xx2 - xx1)
            inter_h = np.maximum(0, yy2 - yy1)
            inter = inter_w * inter_h
            
            area_i = (box_i[2] - box_i[0]) * (box_i[3] - box_i[1])
            area_r = (boxes_r[:, 2] - boxes_r[:, 0]) * (boxes_r[:, 3] - boxes_r[:, 1])
            
            iou = inter / (area_i + area_r - inter + 1e-6)
            
            # Keep boxes with IoU below threshold
            mask = iou < self.iou_threshold
            indices = remaining[mask]
        
        return [detections[i] for i in keep]
    
    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        Run detection on a single image.
        
        Args:
            image: BGR image from cv2.imread()
            
        Returns:
            List of Detection objects
        """
        # Preprocess
        input_tensor, scale, orig_size = self.preprocess(image)
        
        # Set input tensor
        self.interpreter.set_tensor(
            self.input_details[0]['index'],
            input_tensor
        )
        
        # Run inference
        self.interpreter.invoke()
        
        # Get output
        output = self.interpreter.get_tensor(self.output_details[0]['index'])
        
        # Dequantize if needed
        if self.is_quantized and len(self.output_details[0].get('quantization_parameters', {}).get('scales', [])) > 0:
            output_scale = self.output_details[0]['quantization_parameters']['scales'][0]
            output_zp = self.output_details[0]['quantization_parameters']['zero_points'][0]
            output = (output.astype(np.float32) - output_zp) * output_scale
        
        # Postprocess
        return self.postprocess(output, scale, orig_size)
    
    def draw_detections(
        self,
        image: np.ndarray,
        detections: List[Detection],
        show_confidence: bool = True
    ) -> np.ndarray:
        """
        Draw detection boxes on image (memory-efficient for RPi).
        
        Args:
            image: BGR image
            detections: List of Detection objects
            show_confidence: Whether to show confidence scores
            
        Returns:
            Annotated image (modifies in-place for memory efficiency)
        """
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = self.CLASS_COLORS[det.class_name]
            
            # Draw rectangle
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            if show_confidence:
                label = f"{det.class_name[:3]}: {det.confidence:.2f}"
            else:
                label = det.class_name[:3]
            
            # Simplified label drawing for performance
            label_y = max(y1 - 5, 15)
            cv2.putText(
                image, label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
            )
        
        return image
    
    def get_summary(self, detections: List[Detection]) -> dict:
        """Get summary statistics of detections."""
        summary = {name: 0 for name in self.CLASS_NAMES}
        for det in detections:
            summary[det.class_name] += 1
        
        summary['total'] = len(detections)
        summary['contamination_rate'] = (
            (summary['aflatoxin'] + summary['non_aflatoxin_disease']) / 
            max(1, summary['total'])
        )
        
        return summary
    
    def benchmark(self, num_iterations: int = 100) -> dict:
        """
        Run inference benchmark.
        
        Args:
            num_iterations: Number of iterations
            
        Returns:
            Dictionary with benchmark results
        """
        # Create dummy input
        dummy_input = np.random.randint(
            0, 255,
            (self.input_size, self.input_size, 3),
            dtype=np.uint8
        )
        
        # Warmup
        print("Warming up...")
        for _ in range(10):
            self.detect(dummy_input)
        
        # Benchmark
        print(f"Running {num_iterations} iterations...")
        times = []
        for i in range(num_iterations):
            start = time.perf_counter()
            self.detect(dummy_input)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
            
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{num_iterations}")
        
        times = np.array(times)
        
        results = {
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'min_ms': float(np.min(times)),
            'max_ms': float(np.max(times)),
            'median_ms': float(np.median(times)),
            'fps': float(1000.0 / np.mean(times))
        }
        
        print(f"\n📊 Benchmark Results:")
        print(f"   Mean: {results['mean_ms']:.2f}ms")
        print(f"   Std: {results['std_ms']:.2f}ms")
        print(f"   FPS: {results['fps']:.1f}")
        
        return results


def process_image(
    detector: CornKernelDetectorRPi,
    image_path: str,
    output_path: Optional[str] = None
) -> Tuple[List[Detection], dict]:
    """Process a single image."""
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
    
    # Draw and save if requested
    if output_path:
        annotated = detector.draw_detections(image, detections)
        cv2.imwrite(output_path, annotated)
        print(f"Saved: {output_path}")
    
    return detections, summary


def process_camera(
    detector: CornKernelDetectorRPi,
    camera_id: int = 0,
    output_path: Optional[str] = None,
    display: bool = True
):
    """
    Process live camera feed (optimized for RPi Camera).
    
    Args:
        detector: CornKernelDetectorRPi instance
        camera_id: Camera device ID
        output_path: Optional path to save video
        display: Whether to display output
    """
    # Open camera
    cap = cv2.VideoCapture(camera_id)
    
    # Set camera properties for RPi
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open camera {camera_id}")
    
    # Video writer setup
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, 30, (640, 480))
    
    print("Starting camera feed... Press 'q' to quit")
    
    frame_count = 0
    fps_start = time.perf_counter()
    fps_display = 0.0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            # Run detection
            start_time = time.perf_counter()
            detections = detector.detect(frame)
            inference_time = (time.perf_counter() - start_time) * 1000
            
            # Draw detections
            detector.draw_detections(frame, detections)
            
            # Update FPS counter every 10 frames
            frame_count += 1
            if frame_count % 10 == 0:
                elapsed = time.perf_counter() - fps_start
                fps_display = 10.0 / elapsed
                fps_start = time.perf_counter()
            
            # Draw stats
            cv2.putText(
                frame, f"FPS: {fps_display:.1f} | {inference_time:.0f}ms",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )
            
            # Draw detection count
            summary = detector.get_summary(detections)
            status = f"A:{summary['aflatoxin']} H:{summary['healthy']} D:{summary['non_aflatoxin_disease']}"
            cv2.putText(
                frame, status,
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
            )
            
            # Contamination warning
            if summary['aflatoxin'] > 0:
                cv2.putText(
                    frame, "⚠️ AFLATOXIN DETECTED!",
                    (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
                )
            
            # Save frame if recording
            if writer:
                writer.write(frame)
            
            # Display
            if display:
                cv2.imshow('Corn Kernel Detection - RPi', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    
    finally:
        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    
    print(f"Processed {frame_count} frames")


def main():
    parser = argparse.ArgumentParser(
        description='Corn Kernel Aflatoxin Detection - Raspberry Pi'
    )
    parser.add_argument(
        '--model', '-m',
        required=True,
        help='Path to TFLite model (.tflite)'
    )
    parser.add_argument(
        '--source', '-s',
        default='camera',
        help='Image path, "camera", or camera ID'
    )
    parser.add_argument(
        '--output', '-o',
        default=None,
        help='Output path for results'
    )
    parser.add_argument(
        '--threads',
        type=int,
        default=4,
        help='Number of CPU threads (default: 4)'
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
        '--input-size',
        type=int,
        default=416,
        help='Model input size'
    )
    parser.add_argument(
        '--benchmark',
        action='store_true',
        help='Run inference benchmark'
    )
    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Disable display (for headless mode)'
    )
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = CornKernelDetectorRPi(
        model_path=args.model,
        num_threads=args.threads,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        input_size=args.input_size
    )
    
    # Run benchmark if requested
    if args.benchmark:
        detector.benchmark()
        return
    
    # Process based on source
    if args.source == 'camera' or args.source.isdigit():
        camera_id = int(args.source) if args.source.isdigit() else 0
        process_camera(
            detector,
            camera_id=camera_id,
            output_path=args.output,
            display=not args.no_display
        )
    
    elif Path(args.source).is_file():
        source_path = Path(args.source)
        
        if source_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
            # Single image
            output = args.output or str(source_path.parent / f"{source_path.stem}_detected{source_path.suffix}")
            detections, summary = process_image(detector, str(source_path), output)
            
            print(f"\n📊 Results:")
            print(f"   Total kernels: {summary['total']}")
            print(f"   Aflatoxin: {summary['aflatoxin']}")
            print(f"   Healthy: {summary['healthy']}")
            print(f"   Non-aflatoxin disease: {summary['non_aflatoxin_disease']}")
            print(f"   Contamination: {summary['contamination_rate']*100:.1f}%")
            print(f"   Time: {summary['inference_time_ms']:.1f}ms")
        
        else:
            print(f"❌ Unsupported file format: {source_path.suffix}")
    
    elif Path(args.source).is_dir():
        # Directory of images
        source_dir = Path(args.source)
        image_files = list(source_dir.glob('*.jpg')) + list(source_dir.glob('*.png'))
        
        output_dir = Path(args.output) if args.output else source_dir / 'detected'
        output_dir.mkdir(exist_ok=True)
        
        print(f"Processing {len(image_files)} images...")
        
        total_time = 0
        for img_path in image_files:
            output_path = output_dir / f"{img_path.stem}_detected{img_path.suffix}"
            _, summary = process_image(detector, str(img_path), str(output_path))
            total_time += summary['inference_time_ms']
        
        avg_time = total_time / max(1, len(image_files))
        print(f"\n✅ Processed {len(image_files)} images")
        print(f"   Avg time: {avg_time:.1f}ms ({1000/avg_time:.1f} FPS)")
    
    else:
        print(f"❌ Source not found: {args.source}")


if __name__ == '__main__':
    main()
