#!/usr/bin/env python3
"""
Final test of the fixed model with dataset images
"""
import sys
import os
sys.path.append('.')

try:
    from app import predict_image
    print("Successfully imported predict_image from app.py")
except Exception as e:
    print(f"Import error: {e}")
    sys.exit(1)

def test_dataset_predictions():
    """Test predictions with actual dataset images"""
    print("=== Testing Dataset Predictions ===")
    
    # Test real images (should predict "Real")
    print("\n--- REAL Images (should predict 'Real') ---")
    real_images = [
        'dataset/Real/real_0.jpg',
        'dataset/Real/real_1.jpg', 
        'dataset/Real/real_10.jpg',
        'dataset/Real/real_1000.jpg',
        'dataset/Real/real_1001.jpg'
    ]
    
    real_correct = 0
    real_tested = 0
    
    for img_path in real_images:
        if os.path.exists(img_path):
            try:
                result = predict_image(img_path)
                real_tested += 1
                if result == "Real":
                    real_correct += 1
                    print(f"  [CORRECT] {os.path.basename(img_path)}: {result}")
                else:
                    print(f"  [WRONG] {os.path.basename(img_path)}: {result}")
            except Exception as e:
                print(f"  [ERROR] {os.path.basename(img_path)}: {e}")
    
    # Test fake/edited images (should predict "Edited")
    print("\n--- FAKE/EDITED Images (should predict 'Edited') ---")
    fake_images = [
        'dataset/Edited/fake_0.jpg',
        'dataset/Edited/fake_1.jpg',
        'dataset/Edited/fake_10.jpg',
        'dataset/Edited/fake_100.jpg',
        'dataset/Edited/fake_1001.jpg'
    ]
    
    fake_correct = 0
    fake_tested = 0
    
    for img_path in fake_images:
        if os.path.exists(img_path):
            try:
                result = predict_image(img_path)
                fake_tested += 1
                if result == "Edited":
                    fake_correct += 1
                    print(f"  [CORRECT] {os.path.basename(img_path)}: {result}")
                else:
                    print(f"  [WRONG] {os.path.basename(img_path)}: {result}")
            except Exception as e:
                print(f"  [ERROR] {os.path.basename(img_path)}: {e}")
    
    # Calculate and display results
    total_correct = real_correct + fake_correct
    total_tested = real_tested + fake_tested
    
    print(f"\n=== RESULTS SUMMARY ===")
    print(f"Real images: {real_correct}/{real_tested} correct ({100*real_correct/real_tested if real_tested > 0 else 0:.1f}%)")
    print(f"Fake images: {fake_correct}/{fake_tested} correct ({100*fake_correct/fake_tested if fake_tested > 0 else 0:.1f}%)")
    print(f"Overall accuracy: {total_correct}/{total_tested} ({100*total_correct/total_tested if total_tested > 0 else 0:.1f}%)")
    
    if total_correct / total_tested >= 0.7:
        print("\n[SUCCESS] Model is working well! Accuracy >= 70%")
    elif total_correct / total_tested >= 0.5:
        print("\n[PARTIAL] Model is working but could be better. Accuracy >= 50%")
    else:
        print("\n[ISSUE] Model accuracy is still low. May need threshold adjustment.")
    
    return total_correct / total_tested if total_tested > 0 else 0

if __name__ == "__main__":
    accuracy = test_dataset_predictions()
    
    if accuracy < 0.6:
        print("\n=== Troubleshooting Suggestions ===")
        print("1. Try different pre-trained weights (Meso4_DF.h5 instead of Meso4_F2F.h5)")
        print("2. Adjust the prediction threshold (currently 0.5)")
        print("3. Check if the model output needs to be inverted")
        print("4. Verify the dataset labels are correct")
