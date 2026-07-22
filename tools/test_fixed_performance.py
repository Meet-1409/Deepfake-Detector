#!/usr/bin/env python3
"""
Test the performance of the fixed model
"""
import sys
import os
sys.path.append('.')

try:
    from app import predict_image
    print("Successfully imported from fixed app.py")
except Exception as e:
    print(f"Import error: {e}")
    sys.exit(1)

def comprehensive_test():
    """Test the fixed model on the entire dataset"""
    print("=== Comprehensive Performance Test ===")
    
    # Test all real images
    real_dir = "dataset/Real"
    real_correct = 0
    real_total = 0
    real_predictions = []
    
    if os.path.exists(real_dir):
        real_files = [f for f in os.listdir(real_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        print("Testing REAL images (should predict 'Real'):")
        for filename in real_files:
            filepath = os.path.join(real_dir, filename)
            try:
                result = predict_image(filepath)
                real_predictions.append((filename, result))
                
                is_correct = result == "Real"
                if is_correct:
                    real_correct += 1
                real_total += 1
                
                status = "CORRECT" if is_correct else "WRONG"
                print(f"  {filename}: {result} ({status})")
                
            except Exception as e:
                print(f"  ERROR {filename}: {e}")
    
    # Test all fake images
    fake_dir = "dataset/Edited"
    fake_correct = 0
    fake_total = 0
    fake_predictions = []
    
    if os.path.exists(fake_dir):
        fake_files = [f for f in os.listdir(fake_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        print("\nTesting FAKE/EDITED images (should predict 'Edited'):")
        for filename in fake_files:
            filepath = os.path.join(fake_dir, filename)
            try:
                result = predict_image(filepath)
                fake_predictions.append((filename, result))
                
                is_correct = result == "Edited"
                if is_correct:
                    fake_correct += 1
                fake_total += 1
                
                status = "CORRECT" if is_correct else "WRONG"
                print(f"  {filename}: {result} ({status})")
                
            except Exception as e:
                print(f"  ERROR {filename}: {e}")
    
    # Calculate metrics
    real_accuracy = real_correct / real_total if real_total > 0 else 0
    fake_accuracy = fake_correct / fake_total if fake_total > 0 else 0
    overall_accuracy = (real_correct + fake_correct) / (real_total + fake_total) if (real_total + fake_total) > 0 else 0
    
    print(f"\n=== PERFORMANCE RESULTS ===")
    print(f"Real Images:")
    print(f"  Correct: {real_correct}/{real_total} = {real_accuracy:.1%}")
    print(f"Fake Images:")
    print(f"  Correct: {fake_correct}/{fake_total} = {fake_accuracy:.1%}")
    print(f"Overall Accuracy: {real_correct + fake_correct}/{real_total + fake_total} = {overall_accuracy:.1%}")
    
    # Analyze the results
    print(f"\n=== ANALYSIS ===")
    if overall_accuracy >= 0.8:
        print("EXCELLENT: Model is working very well!")
    elif overall_accuracy >= 0.7:
        print("GOOD: Model performance is acceptable.")
    elif overall_accuracy >= 0.6:
        print("FAIR: Model needs some improvement.")
    else:
        print("POOR: Model needs significant improvement.")
    
    # Identify patterns in errors
    real_wrong = [pred for pred in real_predictions if pred[1] != "Real"]
    fake_wrong = [pred for pred in fake_predictions if pred[1] != "Edited"]
    
    if real_wrong:
        print(f"\nReal images incorrectly classified as Edited:")
        for filename, prediction in real_wrong:
            print(f"  - {filename}")
    
    if fake_wrong:
        print(f"\nFake images incorrectly classified as Real:")
        for filename, prediction in fake_wrong:
            print(f"  - {filename}")
    
    return {
        'real_accuracy': real_accuracy,
        'fake_accuracy': fake_accuracy,
        'overall_accuracy': overall_accuracy,
        'real_correct': real_correct,
        'real_total': real_total,
        'fake_correct': fake_correct,
        'fake_total': fake_total
    }

def suggest_improvements(results):
    """Suggest further improvements based on results"""
    print(f"\n=== IMPROVEMENT SUGGESTIONS ===")
    
    real_acc = results['real_accuracy']
    fake_acc = results['fake_accuracy']
    overall_acc = results['overall_accuracy']
    
    if overall_acc < 0.7:
        print("Priority improvements needed:")
        
        if real_acc < fake_acc:
            print("1. REAL IMAGE DETECTION needs improvement:")
            print("   - Consider lowering threshold further (try 0.55 or 0.5)")
            print("   - Check if real images are actually unedited")
            print("   - Verify preprocessing matches training data")
        
        if fake_acc < real_acc:
            print("1. FAKE IMAGE DETECTION needs improvement:")
            print("   - Consider raising threshold (try 0.65 or 0.7)")
            print("   - Check if fake images are actually edited")
            print("   - Try different model variant")
        
        print("2. GENERAL IMPROVEMENTS:")
        print("   - Try ensemble of multiple models")
        print("   - Collect more training data")
        print("   - Fine-tune model on your specific dataset")
        print("   - Check image quality and preprocessing")
    
    else:
        print("Model performance is good! Optional improvements:")
        print("- Fine-tune threshold for specific use cases")
        print("- Add confidence scoring")
        print("- Implement ensemble methods")
        print("- Add explainable AI features")

def main():
    """Main testing function"""
    print("TESTING FIXED MODEL PERFORMANCE")
    print("=" * 40)
    
    results = comprehensive_test()
    suggest_improvements(results)
    
    # Final recommendation
    if results['overall_accuracy'] >= 0.7:
        print(f"\n*** SUCCESS! Model is ready for production use ***")
        print(f"Overall accuracy: {results['overall_accuracy']:.1%}")
    else:
        print(f"\n*** NEEDS MORE WORK ***")
        print(f"Current accuracy: {results['overall_accuracy']:.1%}")
        print("Implement suggested improvements before production use.")

if __name__ == "__main__":
    main()
