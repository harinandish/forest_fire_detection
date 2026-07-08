"""
evaluate.py
Evaluates the trained fire detection model on the test set:
- Classification report, confusion matrix, ROC-AUC
- Saves plots and a text report to output/

Usage:
    python evaluate.py --model models/fire_model.keras --data_dir data
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, roc_curve
)

IMG_SIZE = 224
CLASS_NAMES = ["no_fire", "fire"]


def main():
    parser = argparse.ArgumentParser(description="Evaluate the fire detection model on the test set")
    parser.add_argument("--model", default="models/fire_model.keras")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", default="output")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    model = tf.keras.models.load_model(args.model)

    test_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(args.data_dir, "test"),
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=args.batch_size,
        shuffle=False,
    )

    y_true, y_proba = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0).flatten()
        y_true.extend(labels.numpy().flatten())
        y_proba.extend(preds)

    y_true = np.array(y_true)
    y_proba = np.array(y_proba)
    y_pred = (y_proba >= 0.5).astype(int)

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    auc = roc_auc_score(y_true, y_proba)

    print("=== Classification Report ===")
    print(report)
    print(f"ROC-AUC: {auc:.4f}")

    with open(os.path.join(args.output_dir, "classification_report.txt"), "w") as f:
        f.write(report)
        f.write(f"\nROC-AUC: {auc:.4f}\n")

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(cmap="Oranges")
    plt.title("Confusion Matrix - Forest Fire Detection")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "confusion_matrix.png"))
    plt.close()

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Forest Fire Detection")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "roc_curve.png"))
    plt.close()

    print(f"\nSaved report and plots to {args.output_dir}/")


if __name__ == "__main__":
    main()
