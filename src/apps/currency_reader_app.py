"""Streamlit application for the VisionAid currency counting assistant."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

import streamlit as st

from src.audio.transcription import WhisperTranscriber, extract_first_amount
from src.currency.predictor import CurrencyPredictor, load_default_predictor


@dataclass
class NotePrediction:
    index: int
    filename: str
    denomination: int


@st.cache_resource
def get_predictor() -> CurrencyPredictor:
    return load_default_predictor()


@st.cache_resource
def get_transcriber(model_name: str = "base") -> WhisperTranscriber:
    return WhisperTranscriber(model_name=model_name)


def predict_notes(files: Iterable) -> List[NotePrediction]:
    predictor = get_predictor()
    predictions: List[NotePrediction] = []
    for index, uploaded_file in enumerate(files):
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        denomination = predictor.predict_denomination(uploaded_file)
        predictions.append(
            NotePrediction(
                index=index,
                filename=getattr(uploaded_file, "name", f"note_{index + 1}"),
                denomination=denomination,
            )
        )
    return predictions


def choose_notes_for_amount(
    predictions: List[NotePrediction],
    target_amount: int,
) -> Optional[List[NotePrediction]]:
    """Return a subset of notes that add up exactly to the target amount."""

    predictions = sorted(predictions, key=lambda note: note.index)

    def backtrack(start: int, remaining: int) -> Optional[List[NotePrediction]]:
        if remaining == 0:
            return []
        if start >= len(predictions) or remaining < 0:
            return None

        current = predictions[start]

        # Include current note
        with_current = backtrack(start + 1, remaining - current.denomination)
        if with_current is not None:
            return [current] + with_current

        # Skip current note
        return backtrack(start + 1, remaining)

    return backtrack(0, target_amount)


def fallback_close_sum(
    predictions: List[NotePrediction],
    target_amount: int,
) -> tuple[List[NotePrediction], int]:
    """Greedy helper returning a best-effort list of notes and remaining change."""

    remaining = target_amount
    chosen: List[NotePrediction] = []

    for note in sorted(predictions, key=lambda n: n.denomination, reverse=True):
        if note.denomination <= remaining:
            remaining -= note.denomination
            chosen.append(note)

    return sorted(chosen, key=lambda n: n.index), remaining


def render_predictions(predictions: List[NotePrediction]) -> None:
    st.subheader("Detected denominations")
    for prediction in predictions:
        st.write(
            f"Note {prediction.index + 1}: {prediction.denomination} ₹"
            f" (source: {prediction.filename})"
        )


def main() -> None:
    st.set_page_config(page_title="VisionAid Currency Assistant", page_icon="💱")
    st.title("VisionAid Currency Assistant")
    st.write(
        "Upload photos of Indian currency notes to identify their denominations, "
        "and optionally provide an audio instruction with the amount you need."
    )

    uploaded_images = st.file_uploader(
        "Upload currency note images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    predictions: List[NotePrediction] = []

    if uploaded_images:
        predictions = predict_notes(uploaded_images)
        render_predictions(predictions)

    audio_file = st.file_uploader(
        "Upload an instruction audio clip (optional)",
        type=["m4a", "mp3", "wav", "mp4"],
    )

    if audio_file and predictions:
        transcriber = get_transcriber()
        transcription = transcriber.transcribe(audio_file)
        if transcription:
            st.subheader("Transcription")
            st.write(transcription)
        else:
            st.info("The audio file did not contain any transcribable speech.")

        target_amount = extract_first_amount(transcription) if transcription else None

        if target_amount is None:
            st.warning("No numeric amount was detected in the transcription.")
        else:
            st.subheader(f"Target amount: {target_amount} ₹")
            combination = choose_notes_for_amount(predictions, target_amount)

            if combination:
                st.success("Exact match found. Present the following notes:")
                for note in combination:
                    st.write(f"- Note {note.index + 1} ({note.denomination} ₹)")
            else:
                best_effort, remainder = fallback_close_sum(predictions, target_amount)
                if best_effort:
                    st.info("No exact match found. Closest combination:")
                    for note in best_effort:
                        st.write(f"- Note {note.index + 1} ({note.denomination} ₹)")
                if remainder > 0:
                    st.warning(f"Remaining amount not covered: {remainder} ₹")

    st.caption(
        "Tip: Run this app with `streamlit run src/apps/currency_reader_app.py`."
    )


if __name__ == "__main__":
    main()
