"""
predict.py
Run fire/no-fire inference on a single image.

Usage:
    python predict.py --image path/to/image.jpg --model models/fire_model.keras
"""

import argparse
import numpy as np
import tensorflow as tf

IMG_SIZE = 224
CLASS_NAMES = ["no_fire", "fire"]


def load_and_prepare(path):
    img = tf.keras.utils.load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = tf.keras.utils.img_to_array(img)
    return np.expand_dims(arr, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Predict fire presence in a single image")
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="models/fire_model.keras")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)
    img_arr = load_and_prepare(args.image)

    prob = float(model.predict(img_arr, verbose=0)[0][0])
    label = CLASS_NAMES[1] if prob >= args.threshold else CLASS_NAMES[0]

    print(f"\nImage: {args.image}")
    print(f"Prediction: {label.upper()}")
    print(f"Fire probability: {prob:.4f}")
    if label == "fire":
        print("⚠️  ALERT: Potential wildfire detected!")


if __name__ == "__main__":
    main()
