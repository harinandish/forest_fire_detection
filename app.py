"""
app.py
A minimal Flask API that wraps the trained fire detection model, so it can
be deployed as a service and integrated into an alerting system (e.g. a
monitoring dashboard, SMS/email alert bot, or IoT camera pipeline).

Endpoints:
    GET  /health          -> service health check
    POST /predict         -> multipart/form-data image upload, returns prediction JSON

Usage:
    python app.py
    # then, in another terminal:
    curl -X POST -F "image=@sample.jpg" http://localhost:5000/predict
"""

import io
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from PIL import Image

IMG_SIZE = 224
CLASS_NAMES = ["no_fire", "fire"]
MODEL_PATH = "models/fire_model.keras"

app = Flask(__name__)
model = tf.keras.models.load_model(MODEL_PATH)


def prepare_image(file_bytes):
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype("float32")
    return np.expand_dims(arr, axis=0)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No 'image' file provided"}), 400

    file = request.files["image"]
    img_arr = prepare_image(file.read())

    prob = float(model.predict(img_arr, verbose=0)[0][0])
    label = CLASS_NAMES[1] if prob >= 0.5 else CLASS_NAMES[0]

    response = {
        "prediction": label,
        "fire_probability": round(prob, 4),
        "alert": label == "fire",
    }
    return jsonify(response)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
