"""
video_inference.py
Runs the fire detection model on a video file or live webcam feed,
frame by frame, for real-time early-warning alerts.

Usage:
    python video_inference.py --source path/to/video.mp4
    python video_inference.py --source 0        # webcam
"""

import argparse
import time
import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = 224
CLASS_NAMES = ["no_fire", "fire"]


def preprocess_frame(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.expand_dims(img.astype("float32"), axis=0)
    return img


def main():
    parser = argparse.ArgumentParser(description="Real-time fire detection on video/webcam")
    parser.add_argument("--source", default="0", help="Video file path, or '0' for webcam")
    parser.add_argument("--model", default="models/fire_model.keras")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--sample_every", type=int, default=5,
                         help="Run inference every N frames (reduces compute load)")
    parser.add_argument("--output", default=None, help="Optional path to save annotated video")
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 20
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    frame_idx = 0
    last_label = "no_fire"
    last_prob = 0.0

    print("Starting video inference. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % args.sample_every == 0:
            img = preprocess_frame(frame)
            prob = float(model.predict(img, verbose=0)[0][0])
            last_prob = prob
            last_label = CLASS_NAMES[1] if prob >= args.threshold else CLASS_NAMES[0]

            if last_label == "fire":
                print(f"[frame {frame_idx}] ⚠️  ALERT: Fire detected (prob={prob:.3f}) "
                      f"at {time.strftime('%Y-%m-%d %H:%M:%S')}")

        color = (0, 0, 255) if last_label == "fire" else (0, 200, 0)
        label_text = f"{last_label.upper()} ({last_prob:.2f})"
        cv2.putText(frame, label_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, color, 2, cv2.LINE_AA)

        if writer:
            writer.write(frame)

        cv2.imshow("Forest Fire Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_idx += 1

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
