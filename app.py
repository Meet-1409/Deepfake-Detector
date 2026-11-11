from flask import Flask, request, jsonify, render_template
import os
import threading
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from werkzeug.utils import secure_filename

from model.architecture import build_freq_attention_net
from model import forensics

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
PRETRAINED_DIR = BASE_DIR / 'pretrained'
UPLOAD_FOLDER = BASE_DIR / 'uploads'
FEEDBACK_FOLDER = BASE_DIR / 'feedback_data'
ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png'}

# RealLens weights come from tools/train_reallens.py.
REALLENS_WEIGHTS = Path(os.environ.get('MODEL_WEIGHTS_PATH', PRETRAINED_DIR / 'reallens.h5'))
if not REALLENS_WEIGHTS.is_absolute():
    REALLENS_WEIGHTS = BASE_DIR / REALLENS_WEIGHTS
THRESHOLD_FILE = PRETRAINED_DIR / 'threshold.txt'

# Learning from feedback changes the saved weights, and /feedback has no login,
# so it is off unless REALLENS_ONLINE_LEARNING=1 is set. Feedback is always
# saved to the CSV either way.
ONLINE_LEARNING = os.environ.get('REALLENS_ONLINE_LEARNING') == '1'
ONLINE_TRAIN_THRESHOLD = 5   # fine-tune after every N feedback images
ONLINE_AUG_FACTOR = 10       # augmented copies per feedback image
_online_buffer_X = []
_online_buffer_y = []
_online_lock = threading.Lock()
_online_datagen = ImageDataGenerator(
    horizontal_flip=True,
    rotation_range=10,
    width_shift_range=0.08,
    height_shift_range=0.08,
    zoom_range=0.08,
    fill_mode="nearest",
)

app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024
app.config['FEEDBACK_FOLDER'] = str(FEEDBACK_FOLDER)
UPLOAD_FOLDER.mkdir(exist_ok=True)
FEEDBACK_FOLDER.mkdir(exist_ok=True)


def load_model_with_weights():
    """Returns (model, threshold). Weights come from tools/train_reallens.py."""
    if not REALLENS_WEIGHTS.is_file():
        raise FileNotFoundError(
            f"Model weights not found at {REALLENS_WEIGHTS}. "
            "Run: python3 tools/train_reallens.py"
        )
    m = build_freq_attention_net()
    m.load_weights(str(REALLENS_WEIGHTS))
    try:
        threshold = float(THRESHOLD_FILE.read_text().strip())
    except (OSError, ValueError):
        threshold = 0.5
    # Compiled so the feedback fine-tuning paths can call fit().
    m.compile(
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=1e-5),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    print(f"Loaded RealLens from {REALLENS_WEIGHTS.name} (threshold {threshold})")
    return m, threshold


MODEL_NAME = "RealLens"
ACTIVE_WEIGHTS = REALLENS_WEIGHTS
model, THRESHOLD = load_model_with_weights()


# Preprocess the input image
def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    # Convert BGR to RGB (OpenCV loads as BGR, but model expects RGB)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# Forensic checks for signs of photo editing (see model/forensics.py)
def detect_edits(image_path):
    """Returns (list of flagged findings as text, full forensic report)."""
    report = forensics.analyze(image_path)
    flagged = [f["detail"] for f in report["findings"] if f["flagged"]]
    return flagged or ['No signs of editing found by the forensic checks'], report

# Model score: probability that the image is generated or manipulated
def predict_image_details(image_path):
    img = preprocess_image(image_path)
    prediction = float(model.predict(img, verbose=0)[0][0])
    result = "Edited" if prediction > THRESHOLD else "Real"
    # Confidence: distance from the threshold, scaled to 0-1
    side = (1 - THRESHOLD) if prediction > THRESHOLD else THRESHOLD
    confidence = min(abs(prediction - THRESHOLD) / max(side, 1e-6), 1.0)
    print(f"{image_path}: score {prediction:.4f}, threshold {THRESHOLD}, {result}")
    return result, float(confidence), prediction


def predict_image(image_path):
    return predict_image_details(image_path)[0]

# ── incremental online training ────────────────────────────────────────────────
def online_train(image_path, label_int):
    """
    Add one image to the in-memory buffer.  When the buffer reaches
    ONLINE_TRAIN_THRESHOLD samples, do a quick in-memory fine-tune and clear it.
    Nothing extra is written to disk.
    """
    global _online_buffer_X, _online_buffer_y

    img = cv2.imread(image_path)
    if img is None:
        return
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256)).astype("float32") / 255.0

    with _online_lock:
        # Augment the new image in memory and add all copies to the buffer
        batch = img[np.newaxis]
        gen = _online_datagen.flow(batch, batch_size=1)
        _online_buffer_X.append(img)
        _online_buffer_y.append(label_int)
        for _ in range(ONLINE_AUG_FACTOR):
            _online_buffer_X.append(next(gen)[0])
            _online_buffer_y.append(label_int)

        buffer_size = len(_online_buffer_X)
        print(f"[online] buffer size: {buffer_size} / {ONLINE_TRAIN_THRESHOLD * (ONLINE_AUG_FACTOR + 1)}")

        if buffer_size >= ONLINE_TRAIN_THRESHOLD * (ONLINE_AUG_FACTOR + 1):
            X = np.array(_online_buffer_X, dtype="float32")
            y = np.array(_online_buffer_y, dtype="float32")
            _online_buffer_X.clear()
            _online_buffer_y.clear()

            print(f"[online] fine-tuning on {len(X)} in-memory samples …")
            model.fit(X, y, epochs=3, batch_size=8, verbose=0)
            # Save updated weights
            model.save_weights(str(ACTIVE_WEIGHTS))
            print("[online] weights updated and saved.")


# Save feedback for retraining
def save_feedback(image_path, correct_label):
    feedback_path = os.path.join(app.config['FEEDBACK_FOLDER'], 'feedback.csv')

    with open(feedback_path, 'a') as f:
        f.write(f"{image_path},{correct_label}\n")

# Retrain the model with the feedback data
def retrain_model():
    feedback_path = os.path.join(app.config['FEEDBACK_FOLDER'], 'feedback.csv')

    if not os.path.exists(feedback_path):
        print("No feedback data found for retraining")
        return

    # Load feedback data
    data = []
    labels = []
    skipped_count = 0
    
    with open(feedback_path, 'r') as f:
        for line_num, line in enumerate(f, 1):
            try:
                parts = line.strip().split(',')
                if len(parts) != 2:
                    skipped_count += 1
                    continue
                    
                image_path, label = parts
                
                # Skip invalid entries
                if image_path == "None" or not image_path or not os.path.exists(image_path):
                    skipped_count += 1
                    continue
                
                img = preprocess_image(image_path)[0]  # Preprocess the image without batch dimension
                data.append(img)
                labels.append(1 if label == "Edited" else 0)
                
            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
                skipped_count += 1
                continue

    if len(data) == 0:
        print("No valid feedback data found for retraining")
        return
        
    print(f"Retraining with {len(data)} samples (skipped {skipped_count} invalid entries)")
    
    data = np.array(data)
    labels = np.array(labels)

    # Need at least 2 samples for train/validation split
    if len(data) < 2:
        print("Not enough data for retraining (need at least 2 samples)")
        return

    # Split into train and validation sets
    X_train, X_val, y_train, y_val = train_test_split(data, labels, test_size=0.2, random_state=42)

    # Fine-tune the model on feedback data
    model.fit(X_train, y_train, epochs=5, validation_data=(X_val, y_val), verbose=1)

    # Save the updated model weights
    output_path = ACTIVE_WEIGHTS.with_name(ACTIVE_WEIGHTS.stem + '_finetuned.h5')
    model.save_weights(str(output_path))
    print("Model retrained and saved successfully!")

# Flask routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    filename = secure_filename(file.filename)
    if not filename or Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Unsupported file type"}), 400

    filepath = UPLOAD_FOLDER / filename
    file.save(filepath)

    model_result, model_confidence, score = predict_image_details(str(filepath))
    detected_edits, report = detect_edits(str(filepath))

    # Final verdict: the model, or strong forensic evidence of editing.
    forensic_hit = forensics.is_strong_evidence(report)
    if model_result == "Edited":
        result, confidence, reason = "Edited", model_confidence, "model"
    elif forensic_hit:
        result, confidence, reason = "Edited", report["flags"] / len(report["findings"]), "forensics"
    else:
        result, confidence, reason = "Real", model_confidence, "model"

    return jsonify({
        "result": result,
        "confidence": confidence,
        "decided_by": reason,
        "model": MODEL_NAME,
        "model_score": score,
        "detected_edits": detected_edits,
        "forensics": report["findings"],
        "filename": filename,
    })

@app.route('/feedback', methods=['POST'])
def receive_feedback():
    try:
        data = request.get_json(silent=True) or {}
        correct_label = data.get('correct_label')
        filename = data.get('filename')
        
        if correct_label not in {"Edited", "Not Edited", "Real"}:
            return jsonify({"error": "Invalid correct_label"}), 400
        filename = secure_filename(filename or '')
        if not filename:
            return jsonify({"error": "Missing filename or correct_label"}), 400
        
        full_path = UPLOAD_FOLDER / filename
        if not full_path.is_file():
            return jsonify({"error": "Uploaded image not found"}), 404
        
        # Save feedback to CSV
        save_feedback(str(full_path), correct_label)

        if ONLINE_LEARNING:
            label_int = 1 if correct_label == "Edited" else 0
            threading.Thread(target=online_train, args=(str(full_path), label_int), daemon=True).start()
            return jsonify({"status": "Feedback received! The model will update in the background."})

        return jsonify({"status": "Feedback received! Thank you for helping improve the model."})

    except Exception as e:
        print(f"Feedback error: {e}")
        return jsonify({"error": "Failed to process feedback"}), 500

@app.route('/retrain', methods=['POST'])
def retrain():
    retrain_model()
    return jsonify({"status": "Model retrained with feedback data!"})

if __name__ == "__main__":
    app.run(debug=True)
