"""
EfficientDet-Lite Inference for Raspberry Pi 4
Corn Kernel Aflatoxin Detection

Optimized for:
- TensorFlow Lite with INT8 quantization
- CPU-only inference with multi-threading
- Memory-efficient processing
- Expected: 5-8 FPS on RPi 4 (Lite0)
"""

import cv2
import numpy as np
import time
import argparse
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass

# TFLite Runtime (preferred on RPi)
try:
    import tflite_runtime.interpreter as tflite
    TFLITE_RUNTIME = True
except ImportError:
    try:
        import tensorflow.lite as tflite
        TFLITE_RUNTIME = False
    except ImportError:
        raise ImportError(
            "TFLite not found. Install:\n"
            "  pip install tflite-runtime  (recommended for RPi)\n"
            "  or: pip install tensorflow"
        )


@dataclass
class Detection:
    """Single detection result."""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str


class EfficientDetDetectorRPi:
    """
    EfficientDet-Lite detector optimized for Raspberry Pi 4.
    
    Features:
    - TFLite with INT8 quantization
    - Multi-threaded CPU inference
    - Memory-efficient processing
    - Expected: 5-8 FPS (Lite0), 3-5 FPS (Lite1)
    """
    
    CLASS_NAMES = ['aflatoxin', 'healthy', 'non_aflatoxin_disease']
    CLASS_COLORS = {
        'aflatoxin': (0, 0, 255),        # Red
        'healthy': (0, 255, 0),           # Green
        'non_aflatoxin_disease': (255, 165, 0)  # Orange
    }
    
    def __init__(
        self,
        model_path: str,
        num_threads: int = 4,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        input_size: int = 320,
    ):
        """
        Initialize RPi detector.
        
        Args:
            model_path: Path to TFLite model
            num_threads: CPU threads (default: 4 for RPi 4)
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold for NMS
            input_size: Model input size
        """
        self.model_path = Path(model_path)
        self.num_threads = num_threads
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        
        # Load model
        self._load_model()
        
        print(f"✅ EfficientDet-Lite loaded: {self.model_path.name}")
        print(f"   Threads: {num_threads}")
        print(f"   Input: {self.input_size}x{self.input_size}")
        print(f"   Quantized: {self.is_quantized}")
    
    def _load_model(self):
        """Load TFLite model."""
        self.interpreter = tflite.Interpreter(
            model_path=str(self.model_path),
            num_threads=self.num_threads
        )
        self.interpreter.allocate_tensors()
        
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Input info
        self.input_shape = self.input_details[0]['shape']
        self.input_dtype = self.input_details[0]['dtype']
        self.is_quantized = self.input_dtype in [np.uint8, np.int8]
        
        # Update input size from model
        if len(self.input_shape) == 4:
            self.input_size = self.input_shape[1]  # NHWC format
        
        # Quantization params
        if self.is_quantized:
            quant = self.input_details[0].get('quantization_parameters', {})
            self.input_scale = quant.get('scales', [1.0])[0] if quant.get('scales') else 1.0
            self.input_zero_point = quant.get('zero_points', [0])[0] if quant.get('zero_points') else 0
    
    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Preprocess image for TFLite inference.
        
        Args:
            image: BGR image
            
        Returns:
            Input tensor, metadata
        """
        orig_h, orig_w = image.shape[:2]
        
        # Resize
        resized = cv2.resize(image, (self.input_size, self.input_size))
        
        # BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Prepare based on quantization
        if self.is_quantized:
            if self.input_dtype == np.uint8:
                input_tensor = rgb.astype(np.uint8)
            else:  # int8
                input_tensor = (rgb.astype(np.float32) - 128).astype(np.int8)
        else:
            input_tensor = rgb.astype(np.float32) / 255.0
        
        # Add batch dimension
        input_tensor = np.expand_dims(input_tensor, axis=0)
        
        meta = {
            'orig_size': (orig_w, orig_h),
            'scale': (self.input_size / orig_w, self.input_size / orig_h),
        }
        
        return input_tensor, meta
    
    def postprocess(self, meta: dict) -> List[Detection]:
        """
        Postprocess TFLite outputs.
        
        Args:
            meta: Preprocessing metadata
            
        Returns:
            List of Detection objects
        """
        detections = []
        orig_w, orig_h = meta['orig_size']
        scale_x, scale_y = meta['scale']
        
        # EfficientDet TFLite outputs (may vary by export):
        # - boxes: [1, num_det, 4] - normalized [y1, x1, y2, x2]
        # - classes: [1, num_det]
        # - scores: [1, num_det]
        # - num_detections: [1]
        
        # Get outputs
        num_outputs = len(self.output_details)
        outputs = []
        for i in range(num_outputs):
            output = self.interpreter.get_tensor(self.output_details[i]['index'])
            
            # Dequantize if needed
            quant = self.output_details[i].get('quantization_parameters', {})
            if quant.get('scales'):
                scale = quant['scales'][0]
                zp = quant['zero_points'][0] if quant.get('zero_points') else 0
                output = (output.astype(np.float32) - zp) * scale
            
            outputs.append(output)
        
        # Parse outputs (format depends on export)
        if num_outputs >= 4:
            # Standard TFLite detection output
            boxes = outputs[0][0]      # [num_det, 4]
            classes = outputs[1][0]    # [num_det]
            scores = outputs[2][0]     # [num_det]
            num_det = int(outputs[3][0]) if len(outputs) > 3 else len(scores)
        elif num_outputs == 1:
            # Combined output: [batch, num_det, 6] = [x1, y1, x2, y2, score, class]
            output = outputs[0]
            if len(output.shape) == 3:
                output = output[0]
            
            for det in output:
                if len(det) >= 6:
                    x1, y1, x2, y2, score, class_id = det[:6]
                    
                    if score < self.conf_threshold:
                        continue
                    
                    # Scale to original size
                    x1 = int(x1 / scale_x)
                    y1 = int(y1 / scale_y)
                    x2 = int(x2 / scale_x)
                    y2 = int(y2 / scale_y)
                    
                    # Clip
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
            
            return self._nms(detections)
        else:
            return []
        
        # Process standard format
        for i in range(min(num_det, len(scores))):
            score = float(scores[i])
            if score < self.conf_threshold:
                continue
            
            # Boxes are typically [y1, x1, y2, x2] normalized
            box = boxes[i]
            if np.max(box) <= 1.0:  # Normalized
                y1 = int(box[0] * orig_h)
                x1 = int(box[1] * orig_w)
                y2 = int(box[2] * orig_h)
                x2 = int(box[3] * orig_w)
            else:  # Pixel coordinates
                y1, x1, y2, x2 = box[:4]
                x1 = int(x1 / scale_x)
                y1 = int(y1 / scale_y)
                x2 = int(x2 / scale_x)
                y2 = int(y2 / scale_y)
            
            # Clip
            x1 = max(0, min(x1, orig_w))
            y1 = max(0, min(y1, orig_h))
            x2 = max(0, min(x2, orig_w))
            y2 = max(0, min(y2, orig_h))
            
            class_id = int(classes[i])
            if class_id >= len(self.CLASS_NAMES):
                class_id = 0
            
            detections.append(Detection(
                bbox=(x1, y1, x2, y2),
                confidence=score,
                class_id=class_id,
                class_name=self.CLASS_NAMES[class_id]
            ))
        
        return self._nms(detections)
    
    def _nms(self, detections: List[Detection]) -> List[Detection]:
        """Apply Non-Maximum Suppression."""
        if not detections:
            return []
        
        boxes = np.array([d.bbox for d in detections], dtype=np.float32)
        scores = np.array([d.confidence for d in detections])
        
        indices = np.argsort(scores)[::-1]
        keep = []
        
        while len(indices) > 0:
            i = indices[0]
            keep.append(i)
            
            if len(indices) == 1:
                break
            
            box_i = boxes[i]
            remaining = indices[1:]
            boxes_r = boxes[remaining]
            
            # IoU calculation
            xx1 = np.maximum(box_i[0], boxes_r[:, 0])
            yy1 = np.maximum(box_i[1], boxes_r[:, 1])
            xx2 = np.minimum(box_i[2], boxes_r[:, 2])
            yy2 = np.minimum(box_i[3], boxes_r[:, 3])
            
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            area_i = (box_i[2] - box_i[0]) * (box_i[3] - box_i[1])
            area_r = (boxes_r[:, 2] - boxes_r[:, 0]) * (boxes_r[:, 3] - boxes_r[:, 1])
            
            iou = inter / (area_i + area_r - inter + 1e-6)
            
            indices = remaining[iou < self.iou_threshold]
        
        return [detections[i] for i in keep]
    
    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        Run detection.
        
        Args:
            image: BGR image
            
        Returns:
            List of Detection objects
        """
        input_tensor, meta = self.preprocess(image)
        
        self.interpreter.set_tensor(self.input_details[0]['index'], input_tensor)
        self.interpreter.invoke()
        
        return self.postprocess(meta)
    
    def draw_detections(
        self,
        image: np.ndarray,
        detections: List[Detection],
        show_confidence: bool = True
    ) -> np.ndarray:
        """Draw detections on image (in-place for memory efficiency)."""
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = self.CLASS_COLORS[det.class_name]
            
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            label = f"{det.class_name[:3]}:{det.confidence:.2f}" if show_confidence else det.class_name[:3]
            cv2.putText(image, label, (x1, max(y1-5, 15)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return image
    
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
    
    def benchmark(self, iterations: int = 100) -> dict:
        """Run inference benchmark."""
        dummy = np.random.randint(0, 255, (self.input_size, self.input_size, 3), dtype=np.uint8)
        
        # Warmup
        print("Warming up...")
        for _ in range(10):
            self.detect(dummy)
        
        # Benchmark
        print(f"Running {iterations} iterations...")
        times = []
        for i in range(iterations):
            start = time.perf_counter()
            self.detect(dummy)
            times.append((time.perf_counter() - start) * 1000)
            
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{iterations}")
        
        times = np.array(times)
        results = {
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'min_ms': float(np.min(times)),
            'max_ms': float(np.max(times)),
            'fps': float(1000.0 / np.mean(times))
        }
        
        print(f"\n📊 Benchmark Results:")
        print(f"   Mean: {results['mean_ms']:.2f}ms")
        print(f"   FPS: {results['fps']:.1f}")
        
        return results


def process_image(detector, image_path: str, output_path: Optional[str] = None):
    """Process single image."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load: {image_path}")
    
    start = time.perf_counter()
    detections = detector.detect(image)
    inference_ms = (time.perf_counter() - start) * 1000
    
    summary = detector.get_summary(detections)
    summary['inference_time_ms'] = inference_ms
    
    if output_path:
        annotated = detector.draw_detections(image.copy(), detections)
        cv2.imwrite(output_path, annotated)
        print(f"Saved: {output_path}")
    
    return detections, summary


def process_camera(detector, camera_id: int = 0, output_path: Optional[str] = None, display: bool = True):
    """Process live camera feed."""
    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open camera {camera_id}")
    
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, 30, (640, 480))
    
    print("Camera started. Press 'q' to quit.")
    
    frame_count = 0
    fps_start = time.perf_counter()
    fps_display = 0.0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            start = time.perf_counter()
            detections = detector.detect(frame)
            inference_ms = (time.perf_counter() - start) * 1000
            
            detector.draw_detections(frame, detections)
            
            # FPS counter
            frame_count += 1
            if frame_count % 10 == 0:
                elapsed = time.perf_counter() - fps_start
                fps_display = 10.0 / elapsed
                fps_start = time.perf_counter()
            
            # Overlay
            cv2.putText(frame, f"FPS: {fps_display:.1f} | {inference_ms:.0f}ms",
                       (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            summary = detector.get_summary(detections)
            status = f"A:{summary['aflatoxin']} H:{summary['healthy']} D:{summary['non_aflatoxin_disease']}"
            cv2.putText(frame, status, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            if summary['aflatoxin'] > 0:
                cv2.putText(frame, "AFLATOXIN DETECTED!", (10, 75),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            if writer:
                writer.write(frame)
            
            if display:
                cv2.imshow('EfficientDet-Lite - RPi', frame)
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
    parser = argparse.ArgumentParser(description='EfficientDet-Lite RPi Inference')
    parser.add_argument('--model', '-m', required=True, help='TFLite model path')
    parser.add_argument('--source', '-s', default='camera', help='Image path or "camera"')
    parser.add_argument('--output', '-o', default=None, help='Output path')
    parser.add_argument('--threads', type=int, default=4, help='CPU threads')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='IoU threshold')
    parser.add_argument('--input-size', type=int, default=320, help='Input size')
    parser.add_argument('--benchmark', action='store_true', help='Run benchmark')
    parser.add_argument('--no-display', action='store_true', help='Headless mode')
    
    args = parser.parse_args()
    
    detector = EfficientDetDetectorRPi(
        model_path=args.model,
        num_threads=args.threads,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        input_size=args.input_size,
    )
    
    if args.benchmark:
        detector.benchmark()
        return
    
    if args.source == 'camera' or args.source.isdigit():
        camera_id = int(args.source) if args.source.isdigit() else 0
        process_camera(detector, camera_id, args.output, not args.no_display)
    
    elif Path(args.source).is_file():
        source = Path(args.source)
        output = args.output or str(source.parent / f"{source.stem}_detected{source.suffix}")
        detections, summary = process_image(detector, str(source), output)
        
        print(f"\n📊 Results:")
        print(f"   Total: {summary['total']}")
        print(f"   Aflatoxin: {summary['aflatoxin']}")
        print(f"   Healthy: {summary['healthy']}")
        print(f"   Disease: {summary['non_aflatoxin_disease']}")
        print(f"   Contamination: {summary['contamination_rate']*100:.1f}%")
        print(f"   Time: {summary['inference_time_ms']:.1f}ms")
    
    elif Path(args.source).is_dir():
        source_dir = Path(args.source)
        images = list(source_dir.glob('*.jpg')) + list(source_dir.glob('*.png'))
        
        output_dir = Path(args.output) if args.output else source_dir / 'detected'
        output_dir.mkdir(exist_ok=True)
        
        print(f"Processing {len(images)} images...")
        total_time = 0
        for img in images:
            out = output_dir / f"{img.stem}_detected{img.suffix}"
            _, summary = process_image(detector, str(img), str(out))
            total_time += summary['inference_time_ms']
        
        avg_time = total_time / max(1, len(images))
        print(f"\n✅ Done! Avg: {avg_time:.1f}ms ({1000/avg_time:.1f} FPS)")


if __name__ == '__main__':
    main()
