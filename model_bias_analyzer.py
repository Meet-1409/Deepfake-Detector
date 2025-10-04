#!/usr/bin/env python3
"""
Comprehensive model bias analyzer to fix the 100% fake / 20% real accuracy issue
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
sys.path.append('.')

try:
    from app import preprocess_image, MesoNet, load_model_with_weights
    import cv2
    print("Successfully imported from app.py")
except Exception as e:
    print(f"Import error: {e}")
    sys.exit(1)

def analyze_prediction_distribution():
    """Analyze the distribution of raw prediction scores"""
    print("=== Analyzing Prediction Score Distribution ===")
    
    # Collect predictions from both real and fake images
    real_scores = []
    fake_scores = []
    
    # Test real images
    real_dir = "dataset/Real"
    if os.path.exists(real_dir):
        real_files = [f for f in os.listdir(real_dir) if f.endswith(('.jpg', '.jpeg', '.png'))][:10]
        
        for filename in real_files:
            filepath = os.path.join(real_dir, filename)
            try:
                img = preprocess_image(filepath)
                # Load model fresh to avoid any state issues
                model = load_model_with_weights()
                prediction = model.predict(img, verbose=0)[0][0]
                real_scores.append(prediction)
                print(f"Real {filename}: {prediction:.4f}")
            except Exception as e:
                print(f"Error with {filename}: {e}")
    
    # Test fake images
    fake_dir = "dataset/Edited"
    if os.path.exists(fake_dir):
        fake_files = [f for f in os.listdir(fake_dir) if f.endswith(('.jpg', '.jpeg', '.png'))][:10]
        
        for filename in fake_files:
            filepath = os.path.join(fake_dir, filename)
            try:
                img = preprocess_image(filepath)
                model = load_model_with_weights()
                prediction = model.predict(img, verbose=0)[0][0]
                fake_scores.append(prediction)
                print(f"Fake {filename}: {prediction:.4f}")
            except Exception as e:
                print(f"Error with {filename}: {e}")
    
    # Analyze distributions
    print(f"\n=== Score Analysis ===")
    print(f"Real images - Mean: {np.mean(real_scores):.4f}, Std: {np.std(real_scores):.4f}")
    print(f"Real images - Range: {np.min(real_scores):.4f} to {np.max(real_scores):.4f}")
    print(f"Fake images - Mean: {np.mean(fake_scores):.4f}, Std: {np.std(fake_scores):.4f}")
    print(f"Fake images - Range: {np.min(fake_scores):.4f} to {np.max(fake_scores):.4f}")
    
    # Find optimal threshold
    all_scores = real_scores + fake_scores
    all_labels = [0] * len(real_scores) + [1] * len(fake_scores)  # 0=real, 1=fake
    
    best_threshold = 0.5
    best_accuracy = 0
    
    print(f"\n=== Threshold Optimization ===")
    for threshold in np.arange(0.1, 0.9, 0.05):
        correct = 0
        total = len(all_scores)
        
        for score, label in zip(all_scores, all_labels):
            predicted = 1 if score > threshold else 0
            if predicted == label:
                correct += 1
        
        accuracy = correct / total
        print(f"Threshold {threshold:.2f}: {accuracy:.1%} accuracy ({correct}/{total})")
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold
    
    print(f"\n🎯 OPTIMAL THRESHOLD: {best_threshold:.3f} (Accuracy: {best_accuracy:.1%})")
    
    return real_scores, fake_scores, best_threshold

def test_different_model_variants():
    """Test different pre-trained model variants"""
    print("\n=== Testing Different Model Variants ===")
    
    model_variants = [
        ("Meso4_F2F.h5", "Face2Face trained model"),
        ("Meso4_DF.h5", "DeepFakes trained model"),
        ("MesoInception_F2F.h5", "MesoInception Face2Face"),
        ("MesoInception_DF.h5", "MesoInception DeepFakes")
    ]
    
    test_real = "dataset/Real/real_0.jpg"
    test_fake = "dataset/Edited/fake_0.jpg"
    
    if not (os.path.exists(test_real) and os.path.exists(test_fake)):
        print("Test images not found!")
        return
    
    results = {}
    
    for model_file, description in model_variants:
        model_path = f"pretrained/{model_file}"
        if not os.path.exists(model_path):
            print(f"❌ {model_file}: Not found")
            continue
            
        try:
            # Create fresh model
            if "Inception" in model_file:
                print(f"⚠️  {model_file}: MesoInception architecture not implemented")
                continue
            
            model = MesoNet("Meso4")
            model.load_weights(model_path, by_name=True)
            
            # Test on both images
            real_img = preprocess_image(test_real)
            fake_img = preprocess_image(test_fake)
            
            real_pred = model.predict(real_img, verbose=0)[0][0]
            fake_pred = model.predict(fake_img, verbose=0)[0][0]
            
            # Calculate accuracy with 0.5 threshold
            real_correct = real_pred <= 0.5  # Should be <= 0.5 for real
            fake_correct = fake_pred > 0.5   # Should be > 0.5 for fake
            
            results[model_file] = {
                'real_score': real_pred,
                'fake_score': fake_pred,
                'real_correct': real_correct,
                'fake_correct': fake_correct,
                'description': description
            }
            
            print(f"✅ {model_file}:")
            print(f"   Real: {real_pred:.4f} ({'✓' if real_correct else '✗'})")
            print(f"   Fake: {fake_pred:.4f} ({'✓' if fake_correct else '✗'})")
            
        except Exception as e:
            print(f"❌ {model_file}: Error - {e}")
    
    # Find best model
    best_model = None
    best_score = 0
    
    for model_file, result in results.items():
        score = int(result['real_correct']) + int(result['fake_correct'])
        if score > best_score:
            best_score = score
            best_model = model_file
    
    if best_model:
        print(f"\n🏆 BEST MODEL: {best_model} (Score: {best_score}/2)")
        return best_model
    else:
        print("\n❌ No working models found!")
        return None

def analyze_preprocessing_impact():
    """Test if preprocessing affects predictions"""
    print("\n=== Analyzing Preprocessing Impact ===")
    
    test_image = "dataset/Real/real_0.jpg"
    if not os.path.exists(test_image):
        print("Test image not found!")
        return
    
    model = load_model_with_weights()
    
    # Test different preprocessing approaches
    preprocessing_variants = [
        ("Current (BGR→RGB)", lambda path: preprocess_current(path)),
        ("No color conversion", lambda path: preprocess_no_convert(path)),
        ("Different normalization", lambda path: preprocess_alt_norm(path)),
        ("No resize", lambda path: preprocess_no_resize(path))
    ]
    
    for name, preprocess_func in preprocessing_variants:
        try:
            img = preprocess_func(test_image)
            if img is not None:
                prediction = model.predict(img, verbose=0)[0][0]
                print(f"{name}: {prediction:.4f}")
        except Exception as e:
            print(f"{name}: Error - {e}")

def preprocess_current(image_path):
    """Current preprocessing method"""
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def preprocess_no_convert(image_path):
    """No color conversion (keep BGR)"""
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.resize(img, (256, 256))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def preprocess_alt_norm(image_path):
    """Alternative normalization"""
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256))
    img = img.astype('float32') / 127.5 - 1.0  # Normalize to [-1, 1]
    img = np.expand_dims(img, axis=0)
    return img

def preprocess_no_resize(image_path):
    """No resize (if possible)"""
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    # Check if already 256x256
    if img.shape[:2] != (256, 256):
        return None  # Skip if not right size
        
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def comprehensive_dataset_test(threshold=0.5):
    """Test model on larger dataset sample"""
    print(f"\n=== Comprehensive Dataset Test (threshold={threshold}) ===")
    
    model = load_model_with_weights()
    
    # Test more real images
    real_dir = "dataset/Real"
    real_correct = 0
    real_total = 0
    real_scores = []
    
    if os.path.exists(real_dir):
        real_files = [f for f in os.listdir(real_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        for filename in real_files:
            filepath = os.path.join(real_dir, filename)
            try:
                img = preprocess_image(filepath)
                prediction = model.predict(img, verbose=0)[0][0]
                real_scores.append(prediction)
                
                is_correct = prediction <= threshold  # Real should be <= threshold
                if is_correct:
                    real_correct += 1
                real_total += 1
                
                print(f"Real {filename}: {prediction:.4f} ({'✓' if is_correct else '✗'})")
                
            except Exception as e:
                print(f"Error with {filename}: {e}")
    
    # Test more fake images
    fake_dir = "dataset/Edited"
    fake_correct = 0
    fake_total = 0
    fake_scores = []
    
    if os.path.exists(fake_dir):
        fake_files = [f for f in os.listdir(fake_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        for filename in fake_files:
            filepath = os.path.join(fake_dir, filename)
            try:
                img = preprocess_image(filepath)
                prediction = model.predict(img, verbose=0)[0][0]
                fake_scores.append(prediction)
                
                is_correct = prediction > threshold  # Fake should be > threshold
                if is_correct:
                    fake_correct += 1
                fake_total += 1
                
                print(f"Fake {filename}: {prediction:.4f} ({'✓' if is_correct else '✗'})")
                
            except Exception as e:
                print(f"Error with {filename}: {e}")
    
    # Summary
    real_accuracy = real_correct / real_total if real_total > 0 else 0
    fake_accuracy = fake_correct / fake_total if fake_total > 0 else 0
    overall_accuracy = (real_correct + fake_correct) / (real_total + fake_total) if (real_total + fake_total) > 0 else 0
    
    print(f"\n=== COMPREHENSIVE RESULTS ===")
    print(f"Real images: {real_correct}/{real_total} = {real_accuracy:.1%}")
    print(f"Fake images: {fake_correct}/{fake_total} = {fake_accuracy:.1%}")
    print(f"Overall: {real_correct + fake_correct}/{real_total + fake_total} = {overall_accuracy:.1%}")
    
    return {
        'real_accuracy': real_accuracy,
        'fake_accuracy': fake_accuracy,
        'overall_accuracy': overall_accuracy,
        'real_scores': real_scores,
        'fake_scores': fake_scores,
        'threshold': threshold
    }

def main():
    """Run comprehensive model bias analysis"""
    print("🔍 COMPREHENSIVE MODEL BIAS ANALYSIS")
    print("=" * 50)
    
    # Step 1: Analyze prediction distributions
    real_scores, fake_scores, optimal_threshold = analyze_prediction_distribution()
    
    # Step 2: Test different model variants
    best_model = test_different_model_variants()
    
    # Step 3: Test preprocessing impact
    analyze_preprocessing_impact()
    
    # Step 4: Comprehensive test with optimal threshold
    results = comprehensive_dataset_test(optimal_threshold)
    
    print(f"\n🎯 FINAL RECOMMENDATIONS:")
    print(f"1. Use threshold: {optimal_threshold:.3f} (instead of 0.5)")
    if best_model:
        print(f"2. Best model variant: {best_model}")
    print(f"3. Expected accuracy with fixes: {results['overall_accuracy']:.1%}")
    
    if results['overall_accuracy'] < 0.7:
        print(f"\n⚠️  STILL LOW ACCURACY - Additional issues:")
        print(f"   - Model may be trained on different data distribution")
        print(f"   - Dataset labels might be incorrect")
        print(f"   - Need different model architecture")
        print(f"   - Consider retraining or fine-tuning")

if __name__ == "__main__":
    main()
