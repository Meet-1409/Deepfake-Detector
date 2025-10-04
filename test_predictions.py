#!/usr/bin/env python3
"""
Test model predictions with actual dataset images
"""
import os
import sys

# Try to import required modules
try:
    import cv2
    import numpy as np
    print("OpenCV and NumPy imported successfully")
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    print(f"TensorFlow imported successfully (version: {tf.__version__})")
except ImportError as e:
    print(f"TensorFlow not available: {e}")
    print("Please install TensorFlow: pip install tensorflow")
    sys.exit(1)

def create_mesonet():
    """Create MesoNet model architecture"""
    model = models.Sequential()
    model.add(layers.Input(shape=(256, 256, 3), name='input_layer'))

    # First convolution block
    model.add(layers.Conv2D(8, (3, 3), padding='same', name="conv2d_1"))
    model.add(layers.BatchNormalization(name="batchnorm_1"))
    model.add(layers.ReLU(name="relu_1"))
    model.add(layers.Conv2D(8, (5, 5), padding='same', strides=2, name="conv2d_2"))
    model.add(layers.BatchNormalization(name="batchnorm_2"))
    model.add(layers.ReLU(name="relu_2"))
    model.add(layers.MaxPool2D(pool_size=(2, 2), padding='same', name="maxpool_1"))

    # Second convolution block
    model.add(layers.Conv2D(16, (5, 5), padding='same', name="conv2d_3"))
    model.add(layers.BatchNormalization(name="batchnorm_3"))
    model.add(layers.ReLU(name="relu_3"))
    model.add(layers.Conv2D(16, (5, 5), padding='same', strides=2, name="conv2d_4"))
    model.add(layers.BatchNormalization(name="batchnorm_4"))
    model.add(layers.ReLU(name="relu_4"))
    model.add(layers.MaxPool2D(pool_size=(2, 2), padding='same', name="maxpool_2"))

    # Flattening the feature map into a 1D vector
    model.add(layers.Flatten(name="flatten"))

    # Dense layers
    model.add(layers.Dense(1024, activation='relu', name="dense_1024"))
    model.add(layers.Dense(16, activation='relu', name="dense_16"))

    # Output layer for binary classification
    model.add(layers.Dense(1, activation='sigmoid', name="output_layer"))

    return model

def preprocess_image(image_path):
    """Preprocess image for model input"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def test_model_predictions():
    """Test model predictions with dataset images"""
    print("=== Testing Model Predictions ===")
    
    # Create model
    model = create_mesonet()
    print("Model architecture created")
    
    # Try to load weights
    weights_path = "pretrained/Meso4_F2F.h5"
    if os.path.exists(weights_path):
        try:
            model.load_weights(weights_path, by_name=True)
            print(f"Weights loaded from {weights_path}")
        except Exception as e:
            print(f"Error loading weights: {e}")
            print("Testing with random weights (predictions will be meaningless)")
    else:
        print("Weights file not found, using random weights")
    
    # Test with real images (should predict "Real" or low scores)
    print("\n--- Testing REAL images ---")
    real_dir = "dataset/Real"
    if os.path.exists(real_dir):
        real_files = [f for f in os.listdir(real_dir) if f.endswith(('.jpg', '.jpeg', '.png'))][:5]  # Test first 5
        
        for filename in real_files:
            filepath = os.path.join(real_dir, filename)
            try:
                img = preprocess_image(filepath)
                prediction = model.predict(img, verbose=0)[0][0]
                result = "Edited" if prediction > 0.5 else "Real"
                print(f"  {filename}: {result} (score: {prediction:.4f})")
            except Exception as e:
                print(f"  {filename}: ERROR - {e}")
    
    # Test with edited/fake images (should predict "Edited" or high scores)
    print("\n--- Testing EDITED/FAKE images ---")
    edited_dir = "dataset/Edited"
    if os.path.exists(edited_dir):
        edited_files = [f for f in os.listdir(edited_dir) if f.endswith(('.jpg', '.jpeg', '.png'))][:5]  # Test first 5
        
        for filename in edited_files:
            filepath = os.path.join(edited_dir, filename)
            try:
                img = preprocess_image(filepath)
                prediction = model.predict(img, verbose=0)[0][0]
                result = "Edited" if prediction > 0.5 else "Real"
                print(f"  {filename}: {result} (score: {prediction:.4f})")
            except Exception as e:
                print(f"  {filename}: ERROR - {e}")
    
    # Test model with random input to check if it's working
    print("\n--- Testing with random input ---")
    try:
        random_input = np.random.random((1, 256, 256, 3)).astype('float32')
        random_prediction = model.predict(random_input, verbose=0)[0][0]
        print(f"Random input prediction: {random_prediction:.4f}")
        
        if abs(random_prediction - 0.5) < 0.001:
            print("[WARNING] Model might not be properly trained (output too close to 0.5)")
        elif np.isnan(random_prediction):
            print("[ERROR] Model output is NaN - model is broken")
    except Exception as e:
        print(f"Random input test failed: {e}")

def analyze_model_weights():
    """Analyze the model weight files"""
    print("\n=== Analyzing Model Weights ===")
    
    weight_files = [
        "pretrained/Meso4_F2F.h5",
        "pretrained/Meso4_DF.h5", 
        "pretrained/MesoInception_F2F.h5",
        "pretrained/MesoInception_DF.h5"
    ]
    
    for weight_file in weight_files:
        if os.path.exists(weight_file):
            size = os.path.getsize(weight_file)
            print(f"{weight_file}: {size} bytes ({size/1024:.1f} KB)")
            
            # Try to inspect the file
            try:
                import h5py
                with h5py.File(weight_file, 'r') as f:
                    print(f"  Keys: {list(f.keys())}")
            except ImportError:
                print("  (h5py not available for detailed inspection)")
            except Exception as e:
                print(f"  Error reading file: {e}")
        else:
            print(f"{weight_file}: NOT FOUND")

if __name__ == "__main__":
    analyze_model_weights()
    test_model_predictions()
    
    print("\n=== Summary ===")
    print("If predictions are random/wrong:")
    print("1. Model weights might be corrupted or incomplete")
    print("2. Model architecture might not match the weights")
    print("3. Threshold (0.5) might need adjustment")
    print("4. Try different weight files (DF vs F2F)")
    print("5. Consider retraining or getting proper pre-trained weights")
