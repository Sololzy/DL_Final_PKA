"""Unit tests for 2-stage ONNX pipeline utilities using mock sessions."""
from __future__ import annotations

import unittest

import numpy as np

from final_system.ai_core.inference.onnx_pipeline import (
    TwoStageOnnxPipeline,
    benchmark_callable,
    decode_yolo_outputs,
    nms_boxes,
    preprocess_letterbox,
)
from final_system.ai_core.inference.zone_engine import ZoneEngine, default_three_zone_layout
from final_system.shared.schemas import DetectionLabel, WasteLevel


class _FakeIO:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeDetectorSession:
    def __init__(self, output: np.ndarray) -> None:
        self._output = output

    def get_inputs(self):
        return [_FakeIO("images")]

    def run(self, _outputs, _inputs):
        return [self._output]


class _FakeClassifierSession:
    def __init__(self, brightness_threshold: float = 0.5) -> None:
        self._thresh = brightness_threshold

    def get_inputs(self):
        return [_FakeIO("input")]

    def run(self, _outputs, inputs):
        tensor = inputs["input"]
        mean_val = float(np.mean(tensor))
        prob_on = 0.95 if mean_val >= self._thresh else 0.05
        return [np.array([[prob_on]], dtype=np.float32)]


class TestOnnxPipeline(unittest.TestCase):
    def test_preprocess_letterbox_shape(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        tensor, ratio, (pad_left, pad_top) = preprocess_letterbox(frame, target_size=640)
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertAlmostEqual(ratio, 0.5, places=4)
        self.assertEqual(pad_left, 0.0)
        self.assertEqual(pad_top, 140.0)

    def test_nms_boxes_suppresses_overlap(self) -> None:
        boxes = np.array([
            [10, 10, 100, 100],
            [12, 12, 102, 102],
            [300, 300, 400, 400],
        ], dtype=np.float32)
        scores = np.array([0.9, 0.7, 0.85], dtype=np.float32)
        keep = nms_boxes(boxes, scores, iou_threshold=0.45)
        self.assertEqual(keep, [0, 2])

    def test_decode_yolo_outputs_roundtrip(self) -> None:
        # Original 1280x720 -> letterbox 640: ratio=0.5, pad=(0, 140)
        # Box in orig: (100, 200, 300, 400) -> center (200,300), size (200,200)
        # In letterbox: center (100, 290), size (100, 100)
        raw = np.array([[[100.0, 290.0, 100.0, 100.0, 0.9, 0.1]]], dtype=np.float32).transpose(0, 2, 1)
        out = decode_yolo_outputs(
            raw,
            orig_shape=(720, 1280),
            ratio=0.5,
            pad=(0.0, 140.0),
            class_names={0: "light", 1: "person"},
            conf_thresholds={"light": 0.5, "person": 0.4},
        )
        self.assertEqual(len(out), 1)
        cls_name, bbox, conf = out[0]
        self.assertEqual(cls_name, "light")
        self.assertAlmostEqual(bbox.x1, 100.0, delta=1.0)
        self.assertAlmostEqual(bbox.y1, 200.0, delta=1.0)
        self.assertAlmostEqual(bbox.x2, 300.0, delta=1.0)
        self.assertAlmostEqual(bbox.y2, 400.0, delta=1.0)
        self.assertAlmostEqual(conf, 0.9, places=4)

    def test_two_stage_pipeline_with_zone_engine(self) -> None:
        # White frame in Zone A (light ON), dark frame in Zone B (light OFF), no person -> CRITICAL
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[40:140, 100:260] = 255  # bright light in Zone A
        frame[40:140, 500:660] = 20   # dark light in Zone B

        # In letterbox (ratio=0.5, pad_top=140):
        # Zone A light center (180, 90) -> (90, 185), size (80, 50)
        # Zone B light center (580, 90) -> (290, 185), size (80, 50)
        det_out = np.array([
            [90.0, 185.0, 80.0, 50.0, 0.92, 0.05],
            [290.0, 185.0, 80.0, 50.0, 0.88, 0.05],
        ], dtype=np.float32).T[None, :, :]

        pipe = TwoStageOnnxPipeline(
            detector_session=_FakeDetectorSession(det_out),
            classifier_session=_FakeClassifierSession(brightness_threshold=0.5),
        )
        dets = pipe.predict(frame)
        self.assertEqual(len(dets), 2)
        labels = sorted(d.label.value for d in dets)
        self.assertEqual(labels, [DetectionLabel.LIGHT_OFF.value, DetectionLabel.LIGHT_ON.value])

        assessment = ZoneEngine(default_three_zone_layout(1280, 720, 36.0)).assess(dets)
        self.assertEqual(assessment.waste_level, WasteLevel.CRITICAL)
        self.assertEqual(assessment.wasted_lights, 1)
        self.assertAlmostEqual(assessment.wasted_watts, 36.0)

    def test_benchmark_callable(self) -> None:
        stats = benchmark_callable(lambda: np.sum(np.ones(100)), warmup=2, iterations=10)
        for key in ("iterations", "avg_ms", "p50_ms", "p95_ms", "fps"):
            self.assertIn(key, stats)
        self.assertEqual(stats["iterations"], 10)
        self.assertGreater(stats["fps"], 0.0)


if __name__ == "__main__":
    unittest.main()
