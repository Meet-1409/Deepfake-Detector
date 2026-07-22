#!/usr/bin/env python3
"""
Systematic optimization for F2F model
"""
import sys
import os
import numpy as np
sys.path.append('.')

try:
    from app import preprocess_image, MesoNet
    print("Successfully imported from app.py")
except Exception as e:
    print(f"Import error: {e}")
    sys.exit(1)

def collect_all_predictions():
    """Collect predictions from all dataset images"""
    print("=== Collecting All Predictions ===")
    
    # Load F2F model
    model = MesoNet("Meso4")
    model.load_weights("pretrained/Meso4_F2F.h5", by_name=True)
    
    real_scores = []
    fake_scores = []
    
    # Collect real image scores
    real_dir = "dataset/Real"
    if os.path.exists(real_dir):
        real_files = [f for f in os.listdir(real_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        print(f"Processing {len(real_files)} real images...")
        for filename in real_files:
            filepath = os.path.join(real_dir, filename)
            try:
                img = preprocess_image(filepath)
                prediction = model.predict(img, verbose=0)[0][0]
                real_scores.append(prediction)
                print(f"  Real {filename}: {prediction:.4f}")
            except Exception as e:
                print(f"  Error with {filename}: {e}")
    
    # Collect fake image scores
    fake_dir = "dataset/Edited"
    if os.path.exists(fake_dir):
        fake_files = [f for f in os.listdir(fake_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        print(f"\nProcessing {len(fake_files)} fake images...")
        for filename in fake_files:
            filepath = os.path.join(fake_dir, filename)
            try:
                img = preprocess_image(filepath)
                prediction = model.predict(img, verbose=0)[0][0]
                fake_scores.append(prediction)
                print(f"  Fake {filename}: {prediction:.4f}")
            except Exception as e:
                print(f"  Error with {filename}: {e}")
    
    return real_scores, fake_scores

def find_optimal_threshold(real_scores, fake_scores):
    """Find the optimal threshold using detailed analysis"""
    print(f"\n=== Threshold Optimization ===")
    
    if not real_scores or not fake_scores:
        print("No scores to analyze!")
        return 0.5
    
    # Analyze score distributions
    print(f"Real images ({len(real_scores)}):")
    print(f"  Mean: {np.mean(real_scores):.4f}")
    print(f"  Std:  {np.std(real_scores):.4f}")
    print(f"  Range: {np.min(real_scores):.4f} - {np.max(real_scores):.4f}")
    
    print(f"Fake images ({len(fake_scores)}):")
    print(f"  Mean: {np.mean(fake_scores):.4f}")
    print(f"  Std:  {np.std(fake_scores):.4f}")
    print(f"  Range: {np.min(fake_scores):.4f} - {np.max(fake_scores):.4f}")
    
    # Test thresholds from 0.1 to 0.9
    best_threshold = 0.5
    best_f1_score = 0
    best_accuracy = 0
    
    print(f"\nThreshold analysis:")
    print(f"{'Threshold':<10} {'Accuracy':<10} {'Real Acc':<10} {'Fake Acc':<10} {'F1 Score':<10}")
    print("-" * 50)
    
    for threshold in np.arange(0.1, 0.9, 0.02):
        # Calculate predictions
        real_correct = sum(1 for score in real_scores if score <= threshold)
        fake_correct = sum(1 for score in fake_scores if score > threshold)
        
        # Calculate metrics
        real_accuracy = real_correct / len(real_scores)
        fake_accuracy = fake_correct / len(fake_scores)
        overall_accuracy = (real_correct + fake_correct) / (len(real_scores) + len(fake_scores))
        
        # Calculate F1 score (harmonic mean of precision and recall)
        # For this binary case, F1 = 2 * (real_acc * fake_acc) / (real_acc + fake_acc)
        if real_accuracy + fake_accuracy > 0:
            f1_score = 2 * (real_accuracy * fake_accuracy) / (real_accuracy + fake_accuracy)
        else:
            f1_score = 0
        
        print(f"{threshold:<10.3f} {overall_accuracy:<10.1%} {real_accuracy:<10.1%} {fake_accuracy:<10.1%} {f1_score:<10.3f}")
        
        # Update best based on F1 score (balanced metric)
        if f1_score > best_f1_score:
            best_f1_score = f1_score
            best_threshold = threshold
            best_accuracy = overall_accuracy
    
    print(f"\nBest threshold: {best_threshold:.3f}")
    print(f"Best F1 score: {best_f1_score:.3f}")
    print(f"Best accuracy: {best_accuracy:.1%}")
    
    return best_threshold

def apply_optimal_threshold(threshold):
    """Apply the optimal threshold to app.py"""
    print(f"\n=== Applying Optimal Threshold: {threshold:.3f} ===")
    
    with open('app.py', 'r') as f:
        content = f.read()
    
    # Find and replace threshold
    import re
    
    # Look for threshold = X.XXX pattern
    pattern = r'threshold = [0-9]+\.[0-9]+'
    new_threshold = f'threshold = {threshold:.3f}'
    
    if re.search(pattern, content):
        content = re.sub(pattern, new_threshold, content)
        
        with open('app.py', 'w') as f:
            f.write(content)
        
        print(f"Threshold updated to {threshold:.3f}")
        return True
    else:
        print("Could not find threshold to update")
        return False

def final_validation_test(threshold):
    """Final validation with the optimized threshold"""
    print(f"\n=== Final Validation Test ===")
    
    # Reload app module
    import importlib
    import app
    importlib.reload(app)
    
    # Test representative images
    test_cases = [
        ("dataset/Real/real_0.jpg", "Real"),
        ("dataset/Real/real_1.jpg", "Real"),
        ("dataset/Real/real_10.jpg", "Real"),
        ("dataset/Edited/fake_0.jpg", "Edited"),
        ("dataset/Edited/fake_1.jpg", "Edited"),
        ("dataset/Edited/fake_1022.jpg", "Edited")
    ]
    
    correct = 0
    total = 0
    
    for filepath, expected in test_cases:
        if os.path.exists(filepath):
            try:
                result = app.predict_image(filepath)
                is_correct = result == expected
                if is_correct:
                    correct += 1
                total += 1
                
                status = "CORRECT" if is_correct else "WRONG"
                print(f"{os.path.basename(filepath)}: {result} ({status})")
                
            except Exception as e:
                print(f"Error with {filepath}: {e}")
    
    if total > 0:
        accuracy = correct / total
        print(f"\nFinal validation accuracy: {correct}/{total} = {accuracy:.1%}")
        return accuracy
    else:
        return 0

def main():
    """Main optimization function"""
    print("F2F MODEL OPTIMIZATION")
    print("=" * 30)
    
    # Step 1: Collect all predictions
    real_scores, fake_scores = collect_all_predictions()
    
    if not real_scores or not fake_scores:
        print("ERROR: Could not collect predictions!")
        return
    
    # Step 2: Find optimal threshold
    optimal_threshold = find_optimal_threshold(real_scores, fake_scores)
    
    # Step 3: Apply optimal threshold
    if apply_optimal_threshold(optimal_threshold):
        # Step 4: Final validation
        accuracy = final_validation_test(optimal_threshold)
        
        if accuracy >= 0.7:
            print(f"\n*** OPTIMIZATION SUCCESSFUL! ***")
            print(f"Model accuracy: {accuracy:.1%}")
            print(f"Optimal threshold: {optimal_threshold:.3f}")
            print("Model is ready for use!")
        else:
            print(f"\n*** PARTIAL SUCCESS ***")
            print(f"Model accuracy: {accuracy:.1%}")
            print("May need additional improvements")
    else:
        print("Failed to apply threshold")

if __name__ == "__main__":
    main()
