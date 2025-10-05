"""Depth estimation helpers used by the obstacle detection app."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np

BoundingBox = Tuple[float, float, float, float]


@dataclass
class DetectedObject:
    """Simple structure describing a detected object."""

    label: str
    confidence: float
    bounds: BoundingBox
    average_depth: float


def calculate_object_depth(
    depth_map: np.ndarray,
    bounds: BoundingBox,
    confidence: float,
    confidence_threshold: float = 0.7,
) -> float:
    """Return the average depth for the bounding box if confidence is high enough."""

    if confidence < confidence_threshold:
        return 0.0

    x_min, y_min, x_max, y_max = [int(value) for value in bounds]
    depth_values = depth_map[y_min:y_max, x_min:x_max]
    return float(np.mean(depth_values)) if depth_values.size > 0 else 0.0


def objects_above_threshold(
    detections: Sequence[DetectedObject],
    threshold: float,
) -> Iterable[DetectedObject]:
    """Yield detected objects whose depth exceeds the provided threshold."""

    for detection in detections:
        if detection.average_depth > threshold:
            yield detection


def summarize_detections(detections: Sequence[DetectedObject]) -> List[str]:
    """Return human-readable summaries for Streamlit display."""

    summaries: List[str] = []
    for detection in detections:
        summaries.append(
            f"{detection.label} (confidence {detection.confidence:.2f}) at ~{detection.average_depth:.2f} depth units"
        )
    return summaries
