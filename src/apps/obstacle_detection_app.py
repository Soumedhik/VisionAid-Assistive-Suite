"""Streamlit interface for the VisionAid obstacle detection assistant."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import streamlit as st

from src.obstacle_detection.depth_utils import summarize_detections
from src.obstacle_detection.pipeline import (
    ObstacleDetectionModels,
    load_midas_model,
    load_yolo_model,
    run_detection,
)


@st.cache_resource
def load_models() -> ObstacleDetectionModels:
    yolo = load_yolo_model()
    midas, transform, device = load_midas_model()
    return ObstacleDetectionModels(yolo=yolo, midas=midas, transform=transform, device=device)


def decode_image(uploaded_file) -> Optional[np.ndarray]:
    if uploaded_file is None:
        return None

    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    data = uploaded_file.read()
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    if not data:
        return None

    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    return image


def display_depth_map(depth_map: np.ndarray) -> None:
    normalized = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
    heatmap = cv2.applyColorMap(normalized.astype(np.uint8), cv2.COLORMAP_MAGMA)
    st.image(heatmap, caption="Estimated depth map", channels="BGR", use_column_width=True)


def main() -> None:
    st.set_page_config(page_title="VisionAid Obstacle Detection", page_icon="🦯")
    st.title("VisionAid Obstacle Detection")
    st.write(
        "Upload an image to detect nearby obstacles using YOLOv9 and MiDaS depth estimation."
    )

    depth_threshold = st.slider(
        "Depth warning threshold",
        min_value=1,
        max_value=50,
        value=24,
        help="Objects with an estimated depth greater than this value trigger warnings.",
    )

    uploaded_image = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_image is None:
        st.info("Upload an image to start detecting obstacles.")
        return

    image = decode_image(uploaded_image)
    if image is None:
        st.error("Could not decode the uploaded image.")
        return

    st.image(image, caption="Uploaded image", channels="BGR", use_column_width=True)

    with st.spinner("Running detection..."):
        models = load_models()
        annotated, close_objects, depth_map = run_detection(
            image, models, depth_threshold=float(depth_threshold)
        )

    st.subheader("Detections")
    if close_objects:
        summaries = summarize_detections(close_objects)
        for summary in summaries:
            st.warning(f"Warning: {summary}")
    else:
        st.success("No close obstacles detected above the configured threshold.")

    st.image(
        annotated,
        caption="Annotated detections",
        channels="BGR",
        use_column_width=True,
    )

    with st.expander("Depth map"):
        display_depth_map(depth_map)

    st.caption(
        "Tip: Run this app with `streamlit run src/apps/obstacle_detection_app.py`."
    )


if __name__ == "__main__":
    main()
