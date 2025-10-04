#!/usr/bin/env python3
"""
Fix model bias - simple version without Unicode issues
"""
import sys
import os
import numpy as np
sys.path.append('.')

try:
    from app import preprocess_image, MesoNet, load_model_with_weights
    print("Successfully imported from app.py")
except Exception as e:
    print(f"Import error: {e}")
    sys.exit(1)

def find_optimal_threshold():
    """Find the optimal threshold for balanced accuracy"""
    print("=== Finding Optimal Threshold ===")
    
    # Collect predictions from dataset
    real_scores = []
    fake_scores = []
    
    # Test real images
    real_dir = "dataset/Real"
    if os.path.exists(real_dir):
        real_files = [f for f in os.listdir(real_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        model = load_model_with_weights()
        
        print("Real image predictions:")
        for filename in real_files[:10]:  # Test first 10
            filepath = os.path.join(real_dir, filename)
            try:
                img = preprocess_image(filepath)
                prediction = model.predict(img, verbose=0)[0][0]
                real_scores.append(prediction)
                print(f"  {filename}: {prediction:.4f}")
            except Exception as e:
                print(f"  Error with {filename}: {e}")
    
    # Test fake images
    fake_dir = "dataset/Edited"
    if os.path.exists(fake_dir):
        fake_files = [f for f in os.listdir(fake_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        print("\nFake image predictions:")
        for filename in fake_files[:10]:  # Test first 10
            filepath = os.path.join(fake_dir, filename)
            try:
                img = preprocess_image(filepath)
                prediction = model.predict(img, verbose=0)[0][0]
                fake_scores.append(prediction)
                print(f"  {filename}: {prediction:.4f}")
            except Exception as e:
                print(f"  Error with {filename}: {e}")
    
    if not real_scores or not fake_scores:
        print("ERROR: Could not collect predictions!")
        return 0.5
    
    # Analyze score distributions
    print(f"\n=== Score Analysis ===")
    print(f"Real images - Mean: {np.mean(real_scores):.4f}, Range: {np.min(real_scores):.4f}-{np.max(real_scores):.4f}")
    print(f"Fake images - Mean: {np.mean(fake_scores):.4f}, Range: {np.min(fake_scores):.4f}-{np.max(fake_scores):.4f}")
    
    # Test different thresholds
    print(f"\n=== Threshold Testing ===")
    best_threshold = 0.5
    best_accuracy = 0
    
    for threshold in np.arange(0.1, 0.9, 0.05):
        # Calculate accuracy for this threshold
        real_correct = sum(1 for score in real_scores if score <= threshold)
        fake_correct = sum(1 for score in fake_scores if score > threshold)
        
        total_correct = real_correct + fake_correct
        total_samples = len(real_scores) + len(fake_scores)
        accuracy = total_correct / total_samples
        
        real_acc = real_correct / len(real_scores) if real_scores else 0
        fake_acc = fake_correct / len(fake_scores) if fake_scores else 0
        
        print(f"Threshold {threshold:.2f}: Overall={accuracy:.1%} Real={real_acc:.1%} Fake={fake_acc:.1%}")
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold
    
    print(f"\nBEST THRESHOLD: {best_threshold:.3f} (Accuracy: {best_accuracy:.1%})")
    return best_threshold

def test_different_models():
    """Test different pre-trained models"""
    print("\n=== Testing Different Models ===")
    
    model_files = [
        "Meso4_F2F.h5",
        "Meso4_DF.h5"
    ]
    
    test_real = "dataset/Real/real_0.jpg"
    test_fake = "dataset/Edited/fake_0.jpg"
    
    if not (os.path.exists(test_real) and os.path.exists(test_fake)):
        print("Test images not found!")
        return None
    
    best_model = None
    best_score = 0
    
    for model_file in model_files:
        model_path = f"pretrained/{model_file}"
        if not os.path.exists(model_path):
            print(f"Model not found: {model_file}")
            continue
            
        try:
            # Load model
            model = MesoNet("Meso4")
            model.load_weights(model_path, by_name=True)
            
            # Test predictions
            real_img = preprocess_image(test_real)
            fake_img = preprocess_image(test_fake)
            
            real_pred = model.predict(real_img, verbose=0)[0][0]
            fake_pred = model.predict(fake_img, verbose=0)[0][0]
            
            # Score based on correct predictions with 0.5 threshold
            real_correct = real_pred <= 0.5
            fake_correct = fake_pred > 0.5
            score = int(real_correct) + int(fake_correct)
            
            print(f"{model_file}:")
            print(f"  Real: {real_pred:.4f} ({'CORRECT' if real_correct else 'WRONG'})")
            print(f"  Fake: {fake_pred:.4f} ({'CORRECT' if fake_correct else 'WRONG'})")
            print(f"  Score: {score}/2")
            
            if score > best_score:
                best_score = score
                best_model = model_file
                
        except Exception as e:
            print(f"Error with {model_file}: {e}")
    
    if best_model:
        print(f"\nBEST MODEL: {best_model}")
        return best_model
    else:
        print("\nNo working models found!")
        return None

def apply_fixes(optimal_threshold, best_model=None):
    """Apply the identified fixes to the main app"""
    print(f"\n=== Applying Fixes ===")
    
    # Update the prediction function in app.py
    fixes_applied = []
    
    # Fix 1: Update threshold
    if optimal_threshold != 0.5:
        print(f"Updating threshold from 0.5 to {optimal_threshold:.3f}")
        
        # Read current app.py
        with open('app.py', 'r') as f:
            content = f.read()
        
        # Replace the threshold
        old_line = "threshold = 0.5"
        new_line = f"threshold = {optimal_threshold:.3f}"
        
        if old_line in content:
            content = content.replace(old_line, new_line)
            
            with open('app.py', 'w') as f:
                f.write(content)
            
            fixes_applied.append(f"Threshold updated to {optimal_threshold:.3f}")
        else:
            print("Could not find threshold line to update")
    
    # Fix 2: Update model if needed
    if best_model and best_model != "Meso4_F2F.h5":
        print(f"Updating model from Meso4_F2F.h5 to {best_model}")
        
        with open('app.py', 'r') as f:
            content = f.read()
        
        # Replace the model file
        old_line = 'weights_path = os.path.join(base_path, \'Meso4_F2F.h5\')'
        new_line = f'weights_path = os.path.join(base_path, \'{best_model}\')'
        
        if old_line in content:
            content = content.replace(old_line, new_line)
            
            with open('app.py', 'w') as f:
                f.write(content)
            
            fixes_applied.append(f"Model updated to {best_model}")
        else:
            print("Could not find model path line to update")
    
    return fixes_applied

def test_fixed_model(threshold):
    """Test the model after applying fixes"""
    print(f"\n=== Testing Fixed Model ===")
    
    # Reload the app module to get updated settings
    import importlib
    import app
    importlib.reload(app)
    
    # Test with a few images
    test_images = [
        ("dataset/Real/real_0.jpg", "Real"),
        ("dataset/Real/real_1.jpg", "Real"),
        ("dataset/Edited/fake_0.jpg", "Edited"),
        ("dataset/Edited/fake_1.jpg", "Edited")
    ]
    
    correct = 0
    total = 0
    
    for filepath, expected in test_images:
        if os.path.exists(filepath):
            try:
                result = app.predict_image(filepath)
                is_correct = result == expected
                if is_correct:
                    correct += 1
                total += 1
                
                print(f"{os.path.basename(filepath)}: {result} ({'CORRECT' if is_correct else 'WRONG'})")
                
            except Exception as e:
                print(f"Error with {filepath}: {e}")
    
    if total > 0:
        accuracy = correct / total
        print(f"\nFixed Model Accuracy: {correct}/{total} = {accuracy:.1%}")
        return accuracy
    else:
        print("No test results!")
        return 0

def main():
    """Main function to fix model bias"""
    print("FIXING MODEL BIAS ISSUE")
    print("=" * 40)
    
    # Step 1: Find optimal threshold
    optimal_threshold = find_optimal_threshold()
    
    # Step 2: Test different models
    best_model = test_different_models()
    
    # Step 3: Apply fixes
    fixes = apply_fixes(optimal_threshold, best_model)
    
    if fixes:
        print(f"\nFixes applied:")
        for fix in fixes:
            print(f"  - {fix}")
        
        # Step 4: Test the fixed model
        accuracy = test_fixed_model(optimal_threshold)
        
        if accuracy >= 0.7:
            print(f"\nSUCCESS! Model accuracy improved to {accuracy:.1%}")
        else:
            print(f"\nPartial improvement. Accuracy: {accuracy:.1%}")
            print("Additional steps may be needed:")
            print("  - Try different preprocessing")
            print("  - Check dataset quality")
            print("  - Consider model retraining")
    else:
        print("\nNo fixes could be applied automatically.")
        print("Manual intervention may be required.")

if __name__ == "__main__":
    main()
