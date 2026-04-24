#!/usr/bin/env python3
"""
predict.py - Command Line Application for Flower Image Classification
Udacity AI Programming with Python Nanodegree - Final Project (TensorFlow)

Usage:
    python predict.py /path/to/image saved_model
    python predict.py /path/to/image saved_model --top_k 5
    python predict.py /path/to/image saved_model --category_names label_map.json
"""

import argparse
import json
import numpy as np
from PIL import Image
import tensorflow as tf
import tensorflow_hub as hub


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
IMAGE_SIZE = 224


# ─────────────────────────────────────────────
# Image Processing
# ─────────────────────────────────────────────
def process_image(image_path: str) -> np.ndarray:
    """
    Load and preprocess an image for inference.

    Steps:
      1. Open image with PIL and convert to RGB.
      2. Resize to (IMAGE_SIZE, IMAGE_SIZE).
      3. Normalize pixel values to [0, 1].

    Args:
        image_path: Path to the image file.

    Returns:
        A NumPy array of shape (224, 224, 3) with float32 values in [0, 1].
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    img_array = np.asarray(img, dtype=np.float32) / 255.0
    return img_array


# ─────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────
def predict(image_path: str, model, top_k: int = 5):
    """
    Predict the top-K flower classes for an image.

    Args:
        image_path : Path to the image file.
        model      : Loaded Keras model.
        top_k      : Number of top predictions to return.

    Returns:
        probs  : List of top-K probabilities (descending).
        classes: List of top-K class label strings (1-indexed, as strings).
    """
    # Pre-process and add batch dimension
    img = process_image(image_path)
    img_batch = np.expand_dims(img, axis=0)          # (1, 224, 224, 3)

    # Forward pass
    predictions = model.predict(img_batch)            # (1, num_classes)
    probs_all = predictions[0]                        # (num_classes,)

    # Top-K indices (sorted descending)
    top_k_indices = np.argsort(probs_all)[::-1][:top_k]
    top_k_probs   = probs_all[top_k_indices].tolist()

    # Convert 0-based index → 1-based class label string
    top_k_classes = [str(idx + 1) for idx in top_k_indices]

    return top_k_probs, top_k_classes


# ─────────────────────────────────────────────
# Argument Parser
# ─────────────────────────────────────────────
def get_args():
    parser = argparse.ArgumentParser(
        description="Predict the flower class of an input image using a trained Keras model."
    )
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to the input image file."
    )
    parser.add_argument(
        "saved_model",
        type=str,
        help="Path to the saved Keras model (.h5 file or SavedModel directory)."
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=1,
        help="Return the top K most likely classes. Default: 1."
    )
    parser.add_argument(
        "--category_names",
        type=str,
        default=None,
        help="Path to a JSON file mapping label indices to flower names."
    )
    return parser.parse_args()


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    args = get_args()

    # ── Load the model ──────────────────────────────────────────────────────
    print(f"\n📦  Loading model from: {args.saved_model}")
    try:
        model = tf.keras.models.load_model(
            args.saved_model,
            custom_objects={"KerasLayer": hub.KerasLayer}
        )
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}") from e
    print("✅  Model loaded successfully.\n")

    # ── Load category names (optional) ──────────────────────────────────────
    class_names = None
    if args.category_names:
        with open(args.category_names, "r") as f:
            class_names = json.load(f)
        print(f"🌸  Category names loaded from: {args.category_names}\n")

    # ── Run prediction ───────────────────────────────────────────────────────
    print(f"🖼️   Processing image: {args.image_path}")
    probs, classes = predict(args.image_path, model, top_k=args.top_k)

    # ── Display results ───────────────────────────────────────────────────────
    print(f"\n{'─'*45}")
    print(f"  Top {args.top_k} Prediction(s)")
    print(f"{'─'*45}")
    for rank, (prob, cls) in enumerate(zip(probs, classes), start=1):
        if class_names:
            flower_name = class_names.get(cls, f"Class {cls}")
        else:
            flower_name = f"Class {cls}"
        print(f"  {rank}. {flower_name:<35} {prob * 100:6.2f}%")
    print(f"{'─'*45}\n")


if __name__ == "__main__":
    main()
