# 🔥 Forest Fire Detection using CNN

A deep learning system that detects wildfire presence in images and video frames, built for early alerting and prevention. Uses transfer learning on MobileNetV2 for a lightweight model suitable for real-time and edge deployment, with a full pipeline from dataset curation through to a deployable inference API.

## 📌 Overview

Early detection of forest fires from camera feeds can drastically reduce response time and damage. This project builds an end-to-end system that:
1. Curates and splits a labeled fire / no-fire image dataset
2. Trains a CNN via transfer learning (MobileNetV2) with heavy data augmentation
3. Fine-tunes the top layers for improved accuracy
4. Evaluates with confusion matrix, classification report, and ROC-AUC
5. Runs inference on single images, video files, or a live webcam feed
6. Exposes the model as a Flask API for integration into a real alerting system

## 🛠️ Tech Stack
- **Language:** Python
- **Deep Learning:** TensorFlow / Keras
- **Computer Vision:** OpenCV
- **Deployment:** Flask REST API
- **Libraries:** numpy, pandas, opencv-python, matplotlib, scikit-learn, flask, pillow
- **Model:** MobileNetV2 (ImageNet pretrained) + custom classification head — chosen specifically for its small size and fast inference, since fire detection needs to run in near real time

## 📂 Project Structure
```
forest-fire-detection/
│
├── data/
│   ├── train/
│   │   ├── fire/
│   │   └── no_fire/
│   ├── val/        (same 2 class subfolders)
│   └── test/        (same 2 class subfolders)
│
├── models/
│   └── fire_model.keras     # Trained model (generated)
├── output/
│   ├── accuracy_curve.png
│   ├── loss_curve.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── classification_report.txt
├── sample_videos/            # Place test videos here
│
├── prepare_dataset.py         # Dataset curation & train/val/test split
├── train.py                   # Model training (transfer learning + fine-tuning)
├── evaluate.py                 # Test set evaluation
├── predict.py                  # Single-image inference
├── video_inference.py          # Real-time video/webcam inference with alerts
├── app.py                      # Flask deployment API
├── requirements.txt
└── README.md
```

## ⚙️ Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/forest-fire-detection.git
cd forest-fire-detection
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv
venv\Scripts\activate      # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Get the dataset
This project expects a labeled image dataset with two classes: **fire** and **no_fire**. Public wildfire image datasets (e.g. on Kaggle, such as "Forest Fire Images" or wildfire-specific collections) work well. Download one and place raw images into two folders:
```
raw_dataset/
├── fire/
└── no_fire/
```

Then run the curation script to split them automatically:
```bash
python prepare_dataset.py --input raw_dataset/ --output data/ --train 0.7 --val 0.15
```
This creates the `data/train`, `data/val`, `data/test` structure shown above (70/15/15 split by default).

## ▶️ Usage

### Step 1: Train the model
```bash
python train.py --epochs 12 --fine_tune_epochs 8 --batch_size 32
```
Trains in two stages — frozen MobileNetV2 base first, then fine-tuning the top layers at a low learning rate. Saves the best model (by validation loss) to `models/fire_model.keras` and training curves to `output/`.

### Step 2: Evaluate on the test set
```bash
python evaluate.py --model models/fire_model.keras --data_dir data
```
Outputs a classification report, ROC-AUC score, confusion matrix, and ROC curve, saved to `output/`.

### Step 3: Predict on a single image
```bash
python predict.py --image sample.jpg --model models/fire_model.keras
```

### Step 4: Run real-time detection on a video or webcam
```bash
python video_inference.py --source sample_videos/test_clip.mp4
python video_inference.py --source 0        # webcam
```
Displays a live annotated feed and prints a console alert whenever fire is detected. Use `--sample_every` to control how often inference runs (higher values = faster, lower compute cost).

### Step 5: Deploy as an API
```bash
python app.py
```
Then send an image for prediction:
```bash
curl -X POST -F "image=@sample.jpg" http://localhost:5000/predict
```
Returns:
```json
{
  "prediction": "fire",
  "fire_probability": 0.9123,
  "alert": true
}
```
This API can be wired into a monitoring dashboard, SMS/email alert bot, or IoT camera pipeline for real-world early warning.

## 🧠 How It Works
1. **Transfer learning** with MobileNetV2 reuses ImageNet-pretrained features, needing far less fire-specific training data than a CNN trained from scratch — while staying small enough for real-time inference.
2. **Two-stage training** first adapts the new classification head with the base frozen, then carefully fine-tunes the top convolutional layers at a low learning rate.
3. **Data augmentation** (flips, rotation, zoom, contrast, brightness jitter) helps the model generalize across different lighting conditions, smoke density, and camera angles — critical for real-world fire footage.
4. **Frame sampling** in video inference (`--sample_every`) balances alert responsiveness against compute cost, since running full inference on every frame isn't necessary for early warning.

## 📈 Learning Outcomes
- Dataset curation and reproducible train/val/test splitting
- Data augmentation strategies for robust real-world computer vision
- Deployment-ready inference: image, video/webcam, and REST API pipelines
- Structuring a CV project for integration into a larger alerting system

## 🚧 Known Limitations
- Model accuracy depends heavily on dataset diversity (lighting, smoke vs. actual flame, false positives from sunsets/orange lighting are a known challenge for fire detection models)
- `video_inference.py` currently prints console alerts — hooking this into an actual SMS/email/dashboard notification service is a natural next step
- Not validated against a real deployed camera network; intended as a strong learning/portfolio foundation, not production wildfire infrastructure

## 📜 License
This project is for educational purposes, built as part of a hands-on deep learning and computer vision learning path.

## 🙋 Author
HarINandish
