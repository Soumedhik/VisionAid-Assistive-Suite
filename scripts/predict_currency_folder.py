"""Helper script to batch predict denominations for a folder of images."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from src.currency.predictor import load_default_predictor

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def iter_images(folder: Path) -> Iterable[Path]:
    for path in folder.iterdir():
        if path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        type=Path,
        help="Folder containing currency note images",
    )
    args = parser.parse_args()

    folder = args.folder
    if not folder.exists() or not folder.is_dir():
        raise SystemExit(f"Folder '{folder}' does not exist or is not a directory")

    predictor = load_default_predictor()

    for image_path in iter_images(folder):
        try:
            denomination = predictor.predict_denomination(image_path)
        except Exception as exc:  # noqa: BLE001 - surface errors to the CLI
            print(f"{image_path.name}: failed to predict ({exc})")
        else:
            print(f"{image_path.name}: {denomination} ₹")


if __name__ == "__main__":
    main()
