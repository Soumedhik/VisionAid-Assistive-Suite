"""High-level obstacle detection pipeline stitched together from YOLO and MiDaS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .depth_utils import DetectedObject, calculate_object_depth


@dataclass
class ObstacleDetectionModels:
    yolo: YOLO
    midas: torch.nn.Module
    transform: Callable[[np.ndarray], torch.Tensor]
    device: torch.device


def load_yolo_model(weights: str = "yolov9c.pt") -> YOLO:
    """Return an Ultralytics YOLO model, downloading weights if necessary."""

    return YOLO(weights)


def load_midas_model(model_type: str = "DPT_Large") -> Tuple[torch.nn.Module, any, torch.device]:
    """Load the MiDaS model and its associated transforms."""

    midas = torch.hub.load("intel-isl/MiDaS", model_type)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    midas.to(device)
    midas.eval()

    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    if model_type in {"DPT_Large", "DPT_Hybrid"}:
        transform = midas_transforms.dpt_transform
    else:
        transform = midas_transforms.small_transform

    return midas, transform, device


def run_detection(
    image_array: np.ndarray,
    models: ObstacleDetectionModels,
    depth_threshold: float = 24.0,
) -> Tuple[np.ndarray, List[DetectedObject], np.ndarray]:
    """Execute YOLO + MiDaS and return annotated image and detections."""

    yolo_results = models.yolo(image_array, imgsz=640)
    result = yolo_results[0]

    boxes = result.boxes.xyxy.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    class_names = result.names

    annotated = image_array.copy()

    rgb_image = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
    input_batch = models.transform(rgb_image).to(models.device)
    with torch.no_grad():
        depth_prediction = models.midas(input_batch)
        depth_prediction = torch.nn.functional.interpolate(
            depth_prediction.unsqueeze(1),
            size=rgb_image.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = depth_prediction.cpu().numpy()

    detections: List[DetectedObject] = []

    for box, cls, confidence in zip(boxes, classes, confidences):
        label = class_names[int(cls)] if isinstance(class_names, dict) else str(cls)
        avg_depth = calculate_object_depth(depth_map, tuple(box), float(confidence))
        detections.append(
            DetectedObject(
                label=label,
                confidence=float(confidence),
                bounds=tuple(box),
                average_depth=avg_depth,
            )
        )

        x1, y1, x2, y2 = [int(value) for value in box]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            label,
            (x1, max(y1 - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    close_objects = [
        detection
        for detection in detections
        if detection.average_depth > depth_threshold
    ]

    return annotated, close_objects, depth_map
