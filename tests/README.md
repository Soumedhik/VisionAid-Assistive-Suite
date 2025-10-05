# Tests

Automated tests are not yet implemented. Recommended starting points:

1. **Currency predictor smoke tests**: Load a lightweight mock model and verify that `CurrencyPredictor.predict_denomination` handles valid images and invalid inputs gracefully.
2. **Audio transcription parsing**: Unit-test `extract_first_amount` with a variety of transcription strings, including edge cases with commas or no digits.
3. **Obstacle detection pipeline**: Use synthetic depth maps to ensure `calculate_object_depth` and `run_detection` return consistent values for known bounding boxes.

When tests are added, prefer `pytest` and place new files alongside this README.
