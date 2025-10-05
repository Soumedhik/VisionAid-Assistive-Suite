# Architecture Overview

## System Components

- **Streamlit Apps (`src/apps/`)**
  - `currency_reader_app.py`: orchestrates currency image uploads, prediction, and optional audio instructions.
  - `obstacle_detection_app.py`: performs object detection and depth estimation on uploaded imagery.
- **Core Modules (`src/`)**
  - `currency/predictor.py`: wraps the TensorFlow model and exposes a reusable prediction interface.
  - `audio/transcription.py`: transcription helpers backed by Whisper, including amount extraction utilities.
  - `obstacle_detection/` modules: shared logic for depth calculations and the YOLO + MiDaS execution pipeline.
- **Artifacts (`data/models/`)**
  - Pre-trained Keras model for Indian currency notes.
- **Utilities (`scripts/`)**
  - Batch-processing script to run predictions on archived images.

## Data Flow

```text
User -> Streamlit App -> Preprocessing -> Model Inference -> Post-processing -> Feedback
```

1. **Input capture**: Images or audio files are uploaded through Streamlit.
2. **Preprocessing**: Files are normalised and converted to the formats expected by each model.
3. **Inference**: Currency classification uses TensorFlow/Keras, while obstacle detection relies on YOLOv9 and MiDaS.
4. **Post-processing**: Predictions are translated into human-readable guidance, and visual overlays highlight detections.

## Operational Considerations

- Large artifacts (models, datasets) live under `data/` and are ignored by Git by default.
- Whisper and the vision models are heavy; ensure you have adequate GPU/CPU resources when running locally.
- To keep Streamlit responsive, models are cached via `st.cache_resource` to avoid repeated initialisation.

## Extensibility

- Add new assistive features by creating additional modules under `src/` and corresponding Streamlit apps in `src/apps/`.
- Integrate with hardware (e.g., cameras, microphones) via scripts in `scripts/` that orchestrate data capture before invoking the core modules.
