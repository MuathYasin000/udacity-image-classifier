"""
utils.py - Utility functions for the Image Classifier project.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


IMAGE_SIZE = 224


def load_label_map(json_path: str) -> dict:
    """Load a JSON file mapping class indices (strings) to flower names."""
    with open(json_path, "r") as f:
        return json.load(f)


def process_image(image_path: str) -> np.ndarray:
    """
    Open, resize, and normalise an image.

    Returns:
        np.ndarray of shape (224, 224, 3), dtype float32, values in [0, 1].
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    return np.asarray(img, dtype=np.float32) / 255.0


def display_prediction(image_path: str, probs: list, classes: list,
                        class_names: dict = None) -> None:
    """
    Display the image alongside a horizontal bar chart of the top-K predictions.

    Args:
        image_path  : Path to the original image.
        probs       : List of probabilities (descending).
        classes     : List of class label strings (1-based).
        class_names : Optional dict mapping label → flower name.
    """
    # Resolve flower names
    if class_names:
        labels = [class_names.get(c, f"Class {c}") for c in classes]
    else:
        labels = [f"Class {c}" for c in classes]

    # Load original image for display (no resize)
    img = np.asarray(Image.open(image_path).convert("RGB"))

    fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(14, 5))

    # ── Image panel ─────────────────────────────────────────────
    ax_img.imshow(img)
    ax_img.axis("off")
    title = labels[0] if labels else "Unknown"
    ax_img.set_title(f"Prediction: {title}", fontsize=14, fontweight="bold")

    # ── Bar chart panel ─────────────────────────────────────────
    y_pos = range(len(labels))
    bars = ax_bar.barh(list(y_pos), [p * 100 for p in probs],
                       color="steelblue", edgecolor="white")
    ax_bar.set_yticks(list(y_pos))
    ax_bar.set_yticklabels(labels, fontsize=11)
    ax_bar.invert_yaxis()                       # highest probability on top
    ax_bar.set_xlabel("Probability (%)", fontsize=12)
    ax_bar.set_title("Top Predictions", fontsize=13)
    ax_bar.set_xlim(0, 100)

    # Add percentage labels on bars
    for bar, prob in zip(bars, probs):
        ax_bar.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{prob * 100:.1f}%", va="center", fontsize=10)

    plt.tight_layout()
    plt.savefig("prediction_result.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Figure saved as prediction_result.png")
