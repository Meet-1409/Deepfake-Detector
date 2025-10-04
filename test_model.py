#!/usr/bin/env python3
"""
Test script to diagnose model prediction issues
"""
import os
import sys
import numpy as np
from app import preprocess_image, predict_image, model, load_model_with_weights

def test_predictions():
    print("=== Model Prediction Diagnostics ===\n")
    
    # Test with real images
    print("Testing REAL images (should predict 'Not Edited'):")
    real_images = [
        'dataset/Real/real_0.jpg',
        'dataset/Real/real_1.jpg', 
        'dataset/Real/real_10.jpg'
    ]
    
    for img_path in real_images:
        if os.path.exists(img_path):
            try:
                # Get raw prediction score
                img = preprocess_image(img_path)
                raw_prediction = model.predict(img)[0][0]
                result = predict_image(img_path)
                print(f"  {img_path}: {result} (raw score: {raw_prediction:.4f})")
            except Exception as e:
                print(f"  {img_path}: ERROR - {e}")
        else:
            print(f"  {img_path}: FILE NOT FOUND")
    
    print("\nTesting EDITED/FAKE images (should predict 'Edited'):")
    fake_images = [
        'dataset/Edited/fake_0.jpg',
        'dataset/Edited/fake_1.jpg',
        'dataset/Edited/fake_10.jpg'
    ]
    
    for img_path in fake_images:
        if os.path.exists(img_path):
            try:
                # Get raw prediction score
                img = preprocess_image(img_path)
                raw_prediction = model.predict(img)[0][0]
                result = predict_image(img_path)
                print(f"  {img_path}: {result} (raw score: {raw_prediction:.4f})")
            except Exception as e:
                print(f"  {img_path}: ERROR - {e}")
        else:
            print(f"  {img_path}: FILE NOT FOUND")
    
    # Check model architecture
    print(f"\n=== Model Information ===")
    print(f"Model input shape: {model.input_shape}")
    print(f"Model output shape: {model.output_shape}")
    print(f"Number of layers: {len(model.layers)}")
    
    # Test threshold sensitivity
    print(f"\n=== Threshold Analysis ===")
    print("Current threshold: 0.5 (>0.5 = 'Edited', <=0.5 = 'Not Edited')")
    
    # Check if model weights loaded correctly
    print(f"\n=== Weight Loading Check ===")
    try:
        # Test with a simple array to see if model responds
        test_input = np.random.random((1, 256, 256, 3)).astype('float32')
        test_output = model.predict(test_input)[0][0]
        print(f"Model responds to test input: {test_output:.4f}")
        
        if test_output == 0.5 or np.isnan(test_output):
            print("WARNING: Model may not be properly loaded or trained!")
        
    except Exception as e:
        print(f"Model test failed: {e}")

if __name__ == "__main__":
    test_predictions()
