#!/usr/bin/env python3
"""
Simple test to check basic functionality without full model loading
"""
import os
import cv2
import numpy as np

def test_image_loading():
    """Test if we can load and process images from the dataset"""
    print("=== Testing Image Loading ===")
    
    # Test real images
    real_dir = "dataset/Real"
    if os.path.exists(real_dir):
        real_files = [f for f in os.listdir(real_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        print(f"Found {len(real_files)} real images")
        
        if real_files:
            test_real = os.path.join(real_dir, real_files[0])
            img = cv2.imread(test_real)
            if img is not None:
                print(f"[OK] Successfully loaded real image: {test_real}")
                print(f"  Shape: {img.shape}, dtype: {img.dtype}")
                
                # Test preprocessing
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_resized = cv2.resize(img_rgb, (256, 256))
                img_normalized = img_resized.astype('float32') / 255.0
                print(f"  Preprocessed shape: {img_normalized.shape}")
                print(f"  Value range: {img_normalized.min():.3f} - {img_normalized.max():.3f}")
            else:
                print(f"[ERROR] Failed to load real image: {test_real}")
    
    # Test edited images  
    edited_dir = "dataset/Edited"
    if os.path.exists(edited_dir):
        edited_files = [f for f in os.listdir(edited_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        print(f"Found {len(edited_files)} edited images")
        
        if edited_files:
            test_edited = os.path.join(edited_dir, edited_files[0])
            img = cv2.imread(test_edited)
            if img is not None:
                print(f"[OK] Successfully loaded edited image: {test_edited}")
                print(f"  Shape: {img.shape}, dtype: {img.dtype}")
            else:
                print(f"[ERROR] Failed to load edited image: {test_edited}")

def test_model_files():
    """Check if model files exist"""
    print("\n=== Testing Model Files ===")
    
    model_dir = "pretrained"
    if os.path.exists(model_dir):
        model_files = os.listdir(model_dir)
        print(f"Found model files: {model_files}")
        
        for model_file in model_files:
            if model_file.endswith('.h5'):
                full_path = os.path.join(model_dir, model_file)
                size = os.path.getsize(full_path) / (1024*1024)  # MB
                print(f"  {model_file}: {size:.1f} MB")
    else:
        print("[ERROR] Pretrained model directory not found")

def analyze_feedback_data():
    """Analyze the feedback data to understand the issues"""
    print("\n=== Analyzing Feedback Data ===")
    
    feedback_file = "feedback_data/feedback.csv"
    if os.path.exists(feedback_file):
        with open(feedback_file, 'r') as f:
            lines = f.readlines()
        
        print(f"Total feedback entries: {len(lines)}")
        
        none_count = 0
        edited_count = 0
        real_count = 0
        valid_files = 0
        
        for line in lines:
            parts = line.strip().split(',')
            if len(parts) == 2:
                image_path, label = parts
                if image_path == "None":
                    none_count += 1
                elif os.path.exists(image_path):
                    valid_files += 1
                
                if label == "Edited":
                    edited_count += 1
                elif label in ["Not Edited", "Real"]:
                    real_count += 1
        
        print(f"  'None' entries: {none_count}")
        print(f"  Valid file paths: {valid_files}")
        print(f"  'Edited' labels: {edited_count}")
        print(f"  'Real/Not Edited' labels: {real_count}")
        
        if none_count > 0:
            print("  [WARNING] Found 'None' entries - this causes the feedback processing bug!")
    else:
        print("[ERROR] Feedback file not found")

if __name__ == "__main__":
    test_image_loading()
    test_model_files()
    analyze_feedback_data()
    
    print("\n=== Recommendations ===")
    print("1. The model expects RGB images (256x256) normalized to [0,1]")
    print("2. Clean up 'None' entries in feedback.csv")
    print("3. The model threshold (0.5) might need adjustment")
    print("4. Consider testing with different pre-trained weights")
