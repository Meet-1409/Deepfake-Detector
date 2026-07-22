#!/usr/bin/env python3
"""
Test the fixed model with corrected architecture
"""
import sys
import os

# Add current directory to path
sys.path.append('.')

try:
    from app import preprocess_image, predict_image, model, MesoNet
    import cv2
    import numpy as np
    print("Successfully imported from app.py")
except Exception as e:
    print(f"Import error: {e}")
    sys.exit(1)

def test_fixed_predictions():
    """Test predictions with the fixed model architecture"""
    print("=== Testing Fixed Model Predictions ===")
    
    # Test with a few real images
    print("\n--- Testing REAL images (should predict 'Real') ---")
    real_images = [
        'dataset/Real/real_0.jpg',
        'dataset/Real/real_1.jpg', 
        'dataset/Real/real_10.jpg'
    ]
    
    real_correct = 0
    for img_path in real_images:
        if os.path.exists(img_path):
            try:
                result = predict_image(img_path)
                if result == "Real":
                    real_correct += 1
                    print(f"  ✓ {os.path.basename(img_path)}: {result}")
                else:
                    print(f"  ✗ {os.path.basename(img_path)}: {result}")
            except Exception as e:
                print(f"  ERROR {os.path.basename(img_path)}: {e}")
        else:
            print(f"  MISSING: {img_path}")
    
    # Test with a few fake images
    print("\n--- Testing FAKE/EDITED images (should predict 'Edited') ---")
    fake_images = [
        'dataset/Edited/fake_0.jpg',
        'dataset/Edited/fake_1.jpg',
        'dataset/Edited/fake_10.jpg'
    ]
    
    fake_correct = 0
    for img_path in fake_images:
        if os.path.exists(img_path):
            try:
                result = predict_image(img_path)
                if result == "Edited":
                    fake_correct += 1
                    print(f"  ✓ {os.path.basename(img_path)}: {result}")
                else:
                    print(f"  ✗ {os.path.basename(img_path)}: {result}")
            except Exception as e:
                print(f"  ERROR {os.path.basename(img_path)}: {e}")
        else:
            print(f"  MISSING: {img_path}")
    
    # Calculate accuracy
    total_real = len([p for p in real_images if os.path.exists(p)])
    total_fake = len([p for p in fake_images if os.path.exists(p)])
    total_correct = real_correct + fake_correct
    total_tested = total_real + total_fake
    
    print(f"\n=== Results Summary ===")
    print(f"Real images correct: {real_correct}/{total_real}")
    print(f"Fake images correct: {fake_correct}/{total_fake}")
    print(f"Overall accuracy: {total_correct}/{total_tested} ({100*total_correct/total_tested if total_tested > 0 else 0:.1f}%)")
    
    if total_correct / total_tested < 0.6:
        print("\n⚠️  Low accuracy detected. Possible issues:")
        print("1. Model weights still don't match architecture perfectly")
        print("2. Model might need different preprocessing")
        print("3. Threshold might need adjustment")
        print("4. Pre-trained weights might be for a different task")
    else:
        print("\n✓ Model appears to be working better!")

def test_model_loading():
    """Test if model loads without errors"""
    print("\n=== Testing Model Loading ===")
    try:
        # Create a fresh model
        test_model = MesoNet("Meso4")
        print("✓ Model architecture created successfully")
        
        # Try loading weights
        weights_path = "pretrained/Meso4_F2F.h5"
        test_model.load_weights(weights_path, by_name=True)
        print("✓ Weights loaded successfully")
        
        # Test prediction
        test_input = np.random.random((1, 256, 256, 3)).astype('float32')
        test_output = test_model.predict(test_input, verbose=0)[0][0]
        print(f"✓ Model prediction test: {test_output:.4f}")
        
        return True
        
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        return False

if __name__ == "__main__":
    if test_model_loading():
        test_fixed_predictions()
    else:
        print("Cannot test predictions - model loading failed")
