# VisionAid Assistive Suite

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

VisionAid Assistive Suite is a dual Streamlit application that helps blind and low-vision users with two everyday tasks: identifying Indian currency notes and detecting nearby obstacles with depth-aware warnings. The project packages reusable modules, notebooks, and scripts so you can extend or deploy the experience on your own hardware.

## Features

- **Currency counting assistant** – Classifies uploaded note images with a TensorFlow/Keras model and matches them against audio instructions such as “I need 350 rupees.”
- **Obstacle awareness** – Combines YOLOv9 object detection with MiDaS depth estimation to highlight objects that are too close for comfort.
- **Reusable building blocks** – Modular Python packages (`src/`) expose prediction, transcription, and depth utilities beyond the Streamlit UI.
- **Experimentation ready** – Curated notebooks document training and prototyping workflows for future improvements.

## Installation

1. Clone the repository and enter the project directory:
   ```bash
   git clone https://github.com/<your-username>/visionaid-assistive-suite.git
   cd visionaid-assistive-suite
   ```
2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1  # PowerShell on Windows
   ```
3. Install the dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Usage

### Streamlit applications

Run either app from the repository root:

```bash
streamlit run src/apps/currency_reader_app.py
streamlit run src/apps/obstacle_detection_app.py
```

- **Currency Assistant:** upload one or more note images (`.jpg`, `.jpeg`, `.png`). Optionally attach a short audio clip with the desired cash amount; the app will suggest which notes to present.
- **Obstacle Detection:** upload an image to receive YOLOv9 annotations and MiDaS-derived depth measurements. Adjust the slider to control the warning threshold.

### Currency batch prediction script

```bash
python scripts/predict_currency_folder.py path/to/folder
```

The script prints the predicted denomination for every supported image in the folder.

### Using the currency module programmatically

```python
from src.currency.predictor import load_default_predictor

predictor = load_default_predictor()
denomination = predictor.predict_denomination("sample_note.jpg")
print(f"Detected: {denomination} ₹")
```

## Folder Structure

```
visionaid-assistive-suite/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── data/
│   ├── .gitkeep
│   └── models/
│       ├── .gitkeep
│       └── indian_currency_classifier_early_stopping.h5  # Large model artifact (ignored by git)
├── docs/
│   ├── README.md
│   └── architecture_overview.md
├── notebooks/
│   ├── README.md
│   ├── currency_model_training.ipynb
│   ├── currency_reader_app_exploration.ipynb
│   └── obstacle_detection_pipeline.ipynb
├── scripts/
│   ├── README.md
│   └── predict_currency_folder.py
├── src/
│   ├── __init__.py
│   ├── apps/
│   │   ├── __init__.py
│   │   ├── currency_reader_app.py
│   │   └── obstacle_detection_app.py
│   ├── audio/
│   │   ├── __init__.py
│   │   └── transcription.py
│   ├── currency/
│   │   ├── __init__.py
│   │   └── predictor.py
│   └── obstacle_detection/
│       ├── __init__.py
│       ├── depth_utils.py
│       └── pipeline.py
└── tests/
    └── README.md
```

## Dependencies & Environment

- Python 3.10 or later.
- TensorFlow/Keras for the currency classifier.
- Ultralytics YOLOv9, PyTorch, and MiDaS for obstacle detection.
- Streamlit for user interfaces and OpenAI Whisper for audio transcription.

Large artifacts (for example, the `.h5` Keras model) should live in `data/models/` and can be distributed via an external release or object storage. Consider Git LFS or release assets for files larger than 100 MB.

## Contribution Guidelines

1. Fork the project and create a feature branch (`git checkout -b feature/my-update`).
2. Keep notebooks tidy by clearing outputs before committing.
3. Add or update tests under `tests/` where practical (see suggestions in `tests/README.md`).
4. Submit a pull request describing your changes and any new dependencies.

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

## Acknowledgements

- Built on top of open-source vision models from the Ultralytics and MiDaS communities.
- Whisper transcription powered by OpenAI’s speech recognition models.

---

If you build something with VisionAid, we’d love to hear about it! Open an issue or discussion to share feedback and ideas.





