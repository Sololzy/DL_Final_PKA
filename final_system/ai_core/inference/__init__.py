"""Inference-side logic: 2-Stage ONNX pipeline, Zone ROI Mapping, and Temporal Smoothing."""

from .onnx_pipeline import (
    TwoStageOnnxPipeline,
    benchmark_callable,
    decode_yolo_outputs,
    nms_boxes,
    preprocess_letterbox,
)
from .temporal import MultiRoomTemporalManager, RoomTemporalFilter, TemporalDecision
from .zone_engine import RoomAssessment, ZoneEngine, default_three_zone_layout, point_in_polygon

__all__ = [
    "MultiRoomTemporalManager",
    "RoomAssessment",
    "RoomTemporalFilter",
    "TemporalDecision",
    "TwoStageOnnxPipeline",
    "ZoneEngine",
    "benchmark_callable",
    "decode_yolo_outputs",
    "default_three_zone_layout",
    "nms_boxes",
    "point_in_polygon",
    "preprocess_letterbox",
]
