"""Run an inference pass with the included LKAS Keras model.

Example:
    python src/predict.py path/to/private/image.png

The private road-image dataset is not included in this repository.
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np
from tensorflow.keras.models import load_model

from lkas import preprocess_frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a steering angle")
    parser.add_argument("image", help="Path to a private/local road image")
    parser.add_argument(
        "--model",
        default="models/Z_LKAS_final.h5",
        help="Path to a Keras HDF5 model",
    )
    args = parser.parse_args()

    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    processed = preprocess_frame(image_rgb)
    model = load_model(args.model)

    prediction = model.predict(processed[np.newaxis, ...], verbose=0)
    angle = float(np.asarray(prediction).squeeze())
    print(f"Predicted steering angle: {angle:.2f}")


if __name__ == "__main__":
    main()
