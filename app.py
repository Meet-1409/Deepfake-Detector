from flask import Flask, request, jsonify, render_template
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path
from sklearn.model_selection import train_test_split
from werkzeug.utils import secure_filename

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / 'uploads'
FEEDBACK_FOLDER = BASE_DIR / 'feedback_data'
MODEL_WEIGHTS_PATH = Path(os.environ.get(
    'MODEL_WEIGHTS_PATH', BASE_DIR / 'pretrained' / 'Meso4_F2F.h5'
))
if not MODEL_WEIGHTS_PATH.is_absolute():
    MODEL_WEIGHTS_PATH = BASE_DIR / MODEL_WEIGHTS_PATH
ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png'}

# Folder to store uploaded images
app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024

# Folder to store feedback data
app.config['FEEDBACK_FOLDER'] = str(FEEDBACK_FOLDER)
UPLOAD_FOLDER.mkdir(exist_ok=True)
FEEDBACK_FOLDER.mkdir(exist_ok=True)

# Define the MesoNet architecture
def MesoNet(variant="Meso4"):
    model = models.Sequential()

    if variant == "Meso4":
        model.add(layers.Input(shape=(256, 256, 3), name='input_2'))

        # First convolution block - matching weight file layer names
        model.add(layers.Conv2D(8, (3, 3), padding='same', name="conv2d_5"))
        model.add(layers.BatchNormalization(name="batch_normalization_5"))
        model.add(layers.ReLU())
        model.add(layers.Conv2D(8, (5, 5), padding='same', strides=2, name="conv2d_6"))
        model.add(layers.BatchNormalization(name="batch_normalization_6"))
        model.add(layers.ReLU())
        model.add(layers.MaxPool2D(pool_size=(2, 2), padding='same', name="max_pooling2d_4"))

        # Second convolution block
        model.add(layers.Conv2D(16, (5, 5), padding='same', name="conv2d_7"))
        model.add(layers.BatchNormalization(name="batch_normalization_7"))
        model.add(layers.ReLU())
        model.add(layers.Conv2D(16, (5, 5), padding='same', strides=2, name="conv2d_8"))
        model.add(layers.BatchNormalization(name="batch_normalization_8"))
        model.add(layers.ReLU())
        model.add(layers.MaxPool2D(pool_size=(2, 2), padding='same', name="max_pooling2d_5"))
        
        # Additional pooling to get from 4096 to 1024 features
        model.add(layers.MaxPool2D(pool_size=(2, 2), padding='same', name="max_pooling2d_6"))

        # Flattening the feature map into a 1D vector
        model.add(layers.Flatten(name="flatten_1"))

        # Dense layers (matching the exact weight structure)
        # First dense: 1024 inputs → 16 outputs
        model.add(layers.Dense(16, activation='relu', name="dense_3"))
        
        # Output layer: 16 inputs → 1 output
        model.add(layers.Dense(1, activation='sigmoid', name="dense_4"))

    return model

# Function to load model weights
def load_model_with_weights(variant="Meso4_F2F"):
    if not MODEL_WEIGHTS_PATH.is_file():
        raise FileNotFoundError(
            f"Model weights not found at {MODEL_WEIGHTS_PATH}. "
            "Set MODEL_WEIGHTS_PATH to a valid .h5 file."
        )
    model = MesoNet("Meso4")  # Initialize the Meso4 model architecture
    model.load_weights(str(MODEL_WEIGHTS_PATH), by_name=True)
    return model

# Load the model with default weights
model = load_model_with_weights()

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

# Detect basic types of edits on the image
def detect_edits(image_path):
    original_image = cv2.imread(image_path)

    # Apply detection for blurring, noise, and sharpness as examples of edits
    blur = cv2.Laplacian(original_image, cv2.CV_64F).var()
    edit_types = []

    if blur < 100:  # Threshold for blurring
        edit_types.append('Blurring')

    gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    if sharpness > 1000:
        edit_types.append('Sharpening')

    if np.mean(original_image) < 50:  # Threshold for detecting dark images
        edit_types.append('Brightness Reduction')

    if not edit_types:
        edit_types.append('No significant edits detected')

    return edit_types

# Predict if the image is edited
def predict_image_details(image_path):
    img = preprocess_image(image_path)
    prediction = model.predict(img, verbose=0)[0][0]
    
    # Log the raw prediction for debugging
    print(f"Raw prediction for {image_path}: {prediction:.4f}")
    
    # For MesoNet: higher values typically mean "fake/edited"
    # Using a slightly adjusted threshold for better sensitivity
    threshold = 0.620
    result = "Edited" if prediction > threshold else "Real"
    
    # Additional confidence check
    confidence = abs(prediction - 0.5) * 2  # Convert to 0-1 scale
    print(f"Confidence: {confidence:.2f}")
    
    return result, float(confidence)


def predict_image(image_path):
    return predict_image_details(image_path)[0]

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
    output_path = BASE_DIR / 'pretrained' / 'Meso4_F2F_finetuned.h5'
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

    result, confidence = predict_image_details(str(filepath))
    detected_edits = detect_edits(str(filepath))
    return jsonify({
        "result": result,
        "confidence": confidence,
        "detected_edits": detected_edits,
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
        
        # Save feedback
        save_feedback(str(full_path), correct_label)

        # Don't retrain immediately - it's too resource intensive
        # retrain_model()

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
