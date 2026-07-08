"""
train.py
Trains a CNN to detect wildfire presence in images, using transfer learning
(MobileNetV2, pretrained on ImageNet) chosen for its small footprint so the
final model is fast enough for real-time / edge deployment.

Expected data layout:
    data/
      train/fire/  train/no_fire/
      val/fire/    val/no_fire/
      test/fire/   test/no_fire/

Usage:
    python train.py --epochs 15 --fine_tune_epochs 10 --batch_size 32
"""

import os
import argparse
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMG_SIZE = 224
CLASS_NAMES = ["no_fire", "fire"]


def build_datasets(data_dir, batch_size):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "train"),
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        shuffle=True,
        seed=42,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "val"),
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_ds, val_ds


def build_augmentation():
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.15),
        layers.RandomBrightness(0.15),
    ])


def build_model(fine_tune=False, fine_tune_at=100):
    base_model = MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base_model.trainable = fine_tune

    if fine_tune:
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = build_augmentation()(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=fine_tune)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)
    return model, base_model


def plot_history(history_dict, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for metric in ["accuracy", "loss"]:
        plt.figure()
        plt.plot(history_dict[metric], label=f"train_{metric}")
        plt.plot(history_dict[f"val_{metric}"], label=f"val_{metric}")
        plt.xlabel("Epoch")
        plt.ylabel(metric)
        plt.title(f"Training vs Validation {metric.capitalize()}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{metric}_curve.png"))
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train a Forest Fire Detection CNN")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--fine_tune_epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--model_out", default="models/fire_model.keras")
    parser.add_argument("--output_dir", default="output")
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    train_ds, val_ds = build_datasets(args.data_dir, args.batch_size)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    model, base_model = build_model(fine_tune=False)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    cb = [
        callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        callbacks.ModelCheckpoint(args.model_out, monitor="val_loss", save_best_only=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]

    print("=== Stage 1: Training classification head (base frozen) ===")
    history_1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=cb)

    print("\n=== Stage 2: Fine-tuning top layers of MobileNetV2 ===")
    base_model.trainable = True
    fine_tune_at = 100
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    history_2 = model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs, callbacks=cb)

    combined = {k: history_1.history[k] + history_2.history[k] for k in history_1.history}
    plot_history(combined, args.output_dir)

    model.save(args.model_out)
    print(f"\nModel saved to {args.model_out}")
    print(f"Training curves saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
