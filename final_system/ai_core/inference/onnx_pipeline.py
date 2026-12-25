"""2-Stage ONNX Runtime inference pipeline (YOLOv8 detector + Lamp ON/OFF classifier)."""
from __future__ import annotations

import time
from typing import Callable, Mapping, Sequence

import cv2
import numpy as np

from final_system.shared.schemas import BoundingBox, Detection, DetectionLabel


def preprocess_letterbox(
    frame_bgr: np.ndarray,
    target_size: int = 640,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize BGR frame with aspect-ratio-preserving letterbox padding to NCHW float32 [0, 1]."""
    h, w = frame_bgr.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Empty input frame")

    ratio = min(target_size / h, target_size / w)
    new_w, new_h = max(1, round(w * ratio)), max(1, round(h * ratio))
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = (target_size - new_w) / 2.0
    pad_h = (target_size - new_h) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))

    canvas = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return np.expand_dims(chw, axis=0), ratio, (float(left), float(top))


def nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45,
) -> list[int]:
    """Pure NumPy Non-Maximum Suppression returning kept indices sorted by descending score."""
    if boxes.size == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(scores)[::-1]
    keep: list[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        denom = areas[i] + areas[order[1:]] - inter + 1e-9
        iou = inter / denom
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


def decode_yolo_outputs(
    raw_output: np.ndarray,
    orig_shape: tuple[int, int],
    ratio: float,
    pad: tuple[float, float],
    class_names: Mapping[int, str],
    conf_thresholds: Mapping[str, float] | None = None,
    default_conf: float = 0.4,
    iou_threshold: float = 0.45,
) -> list[tuple[str, BoundingBox, float]]:
    """Decode YOLOv8 `(1, 4+C, N)` or `(1, N, 4+C)` output into original-image boxes."""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    num_attrs = 4 + len(class_names)
    if arr.shape[0] == num_attrs and arr.shape[1] != num_attrs:
        arr = arr.T  # -> (N, 4+C)
    if arr.shape[1] < 5:
        raise ValueError(f"Unexpected YOLO output shape: {raw_output.shape}")

    cx, cy, w, h = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    cls_scores = arr[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(arr.shape[0]), cls_ids]

    orig_h, orig_w = orig_shape
    pad_left, pad_top = pad

    results: list[tuple[str, BoundingBox, float]] = []
    for cls_id, cls_name in class_names.items():
        thresh = conf_thresholds.get(cls_name, default_conf) if conf_thresholds else default_conf
        mask = (cls_ids == cls_id) & (scores >= thresh)
        if not np.any(mask):
            continue

        x1 = (cx[mask] - w[mask] / 2.0 - pad_left) / ratio
        y1 = (cy[mask] - h[mask] / 2.0 - pad_top) / ratio
        x2 = (cx[mask] + w[mask] / 2.0 - pad_left) / ratio
        y2 = (cy[mask] + h[mask] / 2.0 - pad_top) / ratio

        x1 = np.clip(x1, 0.0, float(orig_w))
        y1 = np.clip(y1, 0.0, float(orig_h))
        x2 = np.clip(x2, 0.0, float(orig_w))
        y2 = np.clip(y2, 0.0, float(orig_h))

        valid = (x2 > x1) & (y2 > y1)
        if not np.any(valid):
            continue

        boxes = np.stack([x1[valid], y1[valid], x2[valid], y2[valid]], axis=1)
        cls_s = scores[mask][valid]
        for idx in nms_boxes(boxes, cls_s, iou_threshold=iou_threshold):
            b = boxes[idx]
            results.append((cls_name, BoundingBox(float(b[0]), float(b[1]), float(b[2]), float(b[3])), float(cls_s[idx])))

    return results


def _create_ort_session(model_path: str, providers: Sequence[str] | None = None):
    import onnxruntime as ort

    avail = list(providers) if providers else ["CPUExecutionProvider"]
    return ort.InferenceSession(model_path, providers=avail)


class TwoStageOnnxPipeline:
    """Stage 1 YOLOv8 ONNX detector (`person`, `light`) + Stage 2 ONNX ON/OFF classifier."""

    def __init__(
        self,
        detector_path: str | None = None,
        classifier_path: str | None = None,
        detector_session=None,
        classifier_session=None,
        det_input_size: int = 640,
        cls_input_size: tuple[int, int] = (128, 128),
        class_names: Mapping[int, str] | None = None,
        conf_person: float = 0.40,
        conf_light: float = 0.50,
        iou_threshold: float = 0.45,
        on_threshold: float = 0.50,
        cls_channels_first: bool = False,
        providers: Sequence[str] | None = None,
    ) -> None:
        if detector_session is None and detector_path is None:
            raise ValueError("Provide detector_path or detector_session")
        if classifier_session is None and classifier_path is None:
            raise ValueError("Provide classifier_path or classifier_session")

        self.detector = detector_session if detector_session is not None else _create_ort_session(detector_path, providers)
        self.classifier = classifier_session if classifier_session is not None else _create_ort_session(classifier_path, providers)
        self.det_input_name = self.detector.get_inputs()[0].name
        self.cls_input_name = self.classifier.get_inputs()[0].name
        self.det_input_size = int(det_input_size)
        self.cls_input_size = cls_input_size
        self.class_names: Mapping[int, str] = class_names if class_names is not None else {0: "light", 1: "person"}
        self.conf_thresholds = {"person": float(conf_person), "light": float(conf_light)}
        self.iou_threshold = float(iou_threshold)
        self.on_threshold = float(on_threshold)
        self.cls_channels_first = bool(cls_channels_first)

    def _classify_crop(self, crop_bgr: np.ndarray) -> tuple[DetectionLabel, float]:
        w, h = self.cls_input_size
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if self.cls_channels_first:
            resized = np.transpose(resized, (2, 0, 1))
        tensor = np.expand_dims(resized, axis=0)
        raw = np.asarray(self.classifier.run(None, {self.cls_input_name: tensor})[0], dtype=np.float32).reshape(-1)
        if raw.size == 1:
            prob_on = float(raw[0])
            if not (0.0 <= prob_on <= 1.0):
                prob_on = float(1.0 / (1.0 + np.exp(-prob_on)))
        else:
            # 2-class logits/probs [OFF, ON]
            if np.all(raw >= 0.0) and abs(float(np.sum(raw)) - 1.0) < 1e-2:
                prob_on = float(raw[1])
            else:
                shifted = raw - np.max(raw)
                exps = np.exp(shifted)
                prob_on = float(exps[1] / np.sum(exps))
        if prob_on >= self.on_threshold:
            return DetectionLabel.LIGHT_ON, prob_on
        return DetectionLabel.LIGHT_OFF, 1.0 - prob_on

    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        det_input, ratio, pad = preprocess_letterbox(frame_bgr, target_size=self.det_input_size)
        raw_det = self.detector.run(None, {self.det_input_name: det_input})[0]
        boxes = decode_yolo_outputs(
            raw_det,
            orig_shape=frame_bgr.shape[:2],
            ratio=ratio,
            pad=pad,
            class_names=self.class_names,
            conf_thresholds=self.conf_thresholds,
            iou_threshold=self.iou_threshold,
        )

        detections: list[Detection] = []
        h, w = frame_bgr.shape[:2]
        for cls_name, bbox, conf in boxes:
            if cls_name == "person":
                detections.append(Detection(label=DetectionLabel.PERSON, bbox=bbox, confidence=conf))
            elif cls_name == "light":
                x1, y1 = max(0, int(bbox.x1)), max(0, int(bbox.y1))
                x2, y2 = min(w, int(bbox.x2)), min(h, int(bbox.y2))
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = frame_bgr[y1:y2, x1:x2]
                label, cls_conf = self._classify_crop(crop)
                detections.append(Detection(label=label, bbox=bbox, confidence=float(min(conf, cls_conf))))
        return detections


def benchmark_callable(
    fn: Callable[[], object],
    warmup: int = 5,
    iterations: int = 50,
) -> dict[str, float | int]:
    """Measure average/p50/p95 latency (ms) and throughput (FPS) of an inference callable."""
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    for _ in range(max(0, warmup)):
        fn()
    latencies_ms: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(latencies_ms, dtype=np.float64)
    avg_ms = float(np.mean(arr))
    return {
        "iterations": int(iterations),
        "avg_ms": round(avg_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
    }
